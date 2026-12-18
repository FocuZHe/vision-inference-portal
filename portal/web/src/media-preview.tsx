import { modelQuery, usePreviewModel } from './preview-model';
import { useEffect, useRef, useState } from 'react';
import { dateTime, errorText, fixed, request } from './api';
import { boxesAtFrame, drawBoxes, readCvat, scaleBoxes, type VideoLabels } from './annotations';
import type { Prediction } from './platform-media';

export type ResultRow = { key: string; time: string; source: string; result: Prediction };

export function RecentResults({ rows }: { rows: ResultRow[] }) {
  if (!rows.length) return null;
  return <section className="panel">
    <div className="panel-title"><div><h2>本次识别结果</h2><p>最近 {rows.length} 次返回结果</p></div></div>
    <div className="table-wrap"><table><thead><tr><th>画面时间</th><th>来源</th><th>模型</th><th>目标数</th><th>服务耗时</th></tr></thead>
      <tbody>{rows.map(({ key, time, source, result }) => <tr key={key}>
        <td>{time}</td><td>{source}</td><td>{result.model}</td><td>{result.boxes.length}</td><td>{fixed(result.latency_ms, 1)} ms</td>
      </tr>)}</tbody></table></div>
  </section>;
}

export type ClipTimeline = { fps: number; captured: string[] };

export function MediaViewer({ file, camera, clip }: { file?: File; camera: boolean; clip?: ClipTimeline }) {
  const { model } = usePreviewModel();
  const image = useRef<HTMLImageElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const inputOverlay = useRef<HTMLCanvasElement>(null);
  const output = useRef<HTMLCanvasElement>(null);
  const raw = useRef<HTMLCanvasElement>(null);
  const [url, setUrl] = useState('');
  const [playing, setPlaying] = useState(false);
  const [realTime, setRealTime] = useState(true);
  const [capture, setCapture] = useState(0);
  const [preview, setPreview] = useState<Prediction & { timestamp: number }>();
  const [videoSize, setVideoSize] = useState<{ width: number; height: number }>();
  const [results, setResults] = useState<ResultRow[]>([]);
  const [labels, setLabels] = useState<VideoLabels>();
  const [fps, setFps] = useState(25);
  const [showModel, setShowModel] = useState(true);
  const [error, setError] = useState('');
  const isImage = !!file && (file.type.startsWith('image/') || /\.(png|jpe?g|webp)$/i.test(file.name));
  const clipFrame = (time: number) => Math.min((clip?.captured.length ?? 1) - 1,
    Math.floor(Math.max(0, time) * (clip?.fps ?? 1) + .001));

  useEffect(() => {
    if (file) {
      const object = URL.createObjectURL(file);
      setUrl(object);
      return () => URL.revokeObjectURL(object);
    }
    const player = video.current;
    if (!camera || !player) return;
    if (!navigator.mediaDevices) {
      setError('浏览器需要通过本机地址或 HTTPS 启用摄像头。');
      return;
    }
    let stopped = false;
    let stream: MediaStream;
    navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 } }, audio: false }).then(media => {
      stream = media;
      if (stopped) media.getTracks().forEach(track => track.stop());
      else { player.srcObject = media; return player.play(); }
    }).catch(e => { if (!stopped) setError(errorText(e)); });
    return () => { stopped = true; stream?.getTracks().forEach(track => track.stop()); };
  }, [camera, file]);

  useEffect(() => {
    const continuous = !isImage && playing && realTime;
    if (!continuous && !capture) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    let previousTime = -1;
    async function run() {
      try {
        const source = isImage ? image.current : video.current;
        if (!source) return;
        const width = source instanceof HTMLImageElement ? source.naturalWidth : source.videoWidth;
        const height = source instanceof HTMLImageElement ? source.naturalHeight : source.videoHeight;
        const timestamp = source instanceof HTMLVideoElement ? source.currentTime : 0;
        if (!width || !height) { if (!continuous) setError('画面仍在加载。'); return; }
        if (source instanceof HTMLVideoElement && (source.seeking || source.readyState < 2)) return;
        const frameKey = clip ? clipFrame(timestamp) : timestamp;
        if (continuous && frameKey === previousTime) return;
        previousTime = frameKey;
        const sampled = document.createElement('canvas');
        const scale = Math.min(1, 960 / Math.max(width, height));
        sampled.width = Math.max(1, Math.round(width * scale));
        sampled.height = Math.max(1, Math.round(height * scale));
        sampled.getContext('2d')!.drawImage(source, 0, 0, sampled.width, sampled.height);
        const jpeg = await new Promise<Blob | null>(resolve => sampled.toBlob(resolve, 'image/jpeg', .87));
        if (!jpeg || controller.signal.aborted) return;
        const result = await request<Prediction>('/visual/preview' + modelQuery(model), {
          method: 'POST', body: jpeg, headers: { 'Content-Type': 'image/jpeg' }, signal: controller.signal,
        });
        if (!controller.signal.aborted) {
          raw.current = sampled;
          setPreview({ ...result, timestamp }); setError('');
          const time = isImage ? '单张图像' : clip ? dateTime(clip.captured[frameKey]) : `${fixed(timestamp, 2)} s`;
          const key = `${frameKey}`;
          setResults(previous => [{ key, source: camera ? '本机摄像头' : file?.name ?? '本地媒体', time, result },
            ...previous.filter(row => row.key !== key)].slice(0, 20));
        }
      } catch (e) { if (!controller.signal.aborted) setError(errorText(e)); }
      finally { if (continuous && !controller.signal.aborted) timer = setTimeout(run, 560); }
    }
    void run();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [playing, realTime, isImage, capture, camera, file, clip, model]);

  const frameIndex = Math.floor((preview?.timestamp ?? 0) * fps + .001);
  const labelCount = preview && labels ? boxesAtFrame(labels, frameIndex).length : undefined;
  useEffect(() => {
    const player = video.current;
    const canvas = inputOverlay.current;
    if (!player || !canvas || !videoSize) return;
    const ctx = canvas.getContext('2d')!;
    let token = 0;
    const paint = (time: number) => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const delta = preview ? time - preview.timestamp : null;
      const matches = preview && (clip ? clipFrame(time) === clipFrame(preview.timestamp) : delta != null && delta >= -.04 && delta <= .85);
      if (showModel && matches) {
        drawBoxes(ctx, scaleBoxes(preview.boxes, canvas.width / preview.width, canvas.height / preview.height), '#76efb1');
      }
    };
    const sync = () => paint(player.currentTime);
    const nextFrame: VideoFrameRequestCallback = (_now, { mediaTime }) => {
      paint(mediaTime);
      token = player.requestVideoFrameCallback(nextFrame);
    };
    const events = ['loadeddata', 'seeked', 'pause', 'timeupdate'];
    if (typeof player.requestVideoFrameCallback === 'function') token = player.requestVideoFrameCallback(nextFrame);
    for (const event of events) player.addEventListener(event, sync);
    sync();
    return () => {
      if (token) player.cancelVideoFrameCallback(token);
      for (const event of events) player.removeEventListener(event, sync);
    };
  }, [url, preview, showModel, clip, videoSize]);

  useEffect(() => {
    const canvas = output.current;
    const frame = raw.current;
    if (!preview || !canvas || !frame) return;
    const ctx = canvas.getContext('2d')!;
    ctx.drawImage(frame, 0, 0, canvas.width, canvas.height);
    drawBoxes(ctx, preview.boxes, '#76efb1');
  }, [preview]);

  async function importLabels(input?: File) {
    if (!input) return;
    try {
      if (input.size > 2 * 1024 ** 2) throw new Error('CVAT XML 须小于 2 MiB。');
      setLabels(readCvat(await input.text())); setError('');
    } catch (e) { setError(errorText(e)); }
  }
  return <>
    <section className="panel">
      <div className="panel-title"><div><h2>{camera ? '本机摄像头' : file?.name}</h2><p>右侧固定显示完成推理的那一帧和对应结果。</p></div><button className="primary" onClick={() => setCapture(n => n + 1)}>识别当前画面</button></div>
      {error && <p className="notice error" role="alert">{error}</p>}
      <div className="visual-toolbar">
        {file && !isImage && <button onClick={() => {
          if (playing) video.current?.pause();
          else { setRealTime(true); video.current?.play().catch(e => setError(errorText(e))); }
        }}>{playing ? '暂停视频' : '播放并识别'}</button>}
        {!isImage && <label className="inline-label"><input type="checkbox" checked={realTime} onChange={event => setRealTime(event.target.checked)} />播放时持续识别</label>}
        {!isImage && <label className="inline-label"><input type="checkbox" checked={showModel} onChange={event => setShowModel(event.target.checked)} />在视频上显示识别框</label>}
        {file && !clip && !isImage && <label>导入视频轨迹 · CVAT XML<input type="file" accept=".xml,application/xml,text/xml" onChange={event => void importLabels(event.target.files?.[0])} /></label>}
        {labels && <label>标注视频帧率<input type="number" min="1" max="120" step="0.001" value={fps} onChange={event => { const rate = +event.target.value; if (rate >= 1 && rate <= 120) setFps(rate); }} /></label>}
      </div>
    </section>
    <div className="comparison-grid">
      <section className="panel picture">
        <div className="panel-title"><div><h2>{isImage ? '输入图像' : '视频画面'}</h2><p>{camera ? '实时摄像头' : clip ? '平台留存帧片段' : '本地媒体预览'}</p></div></div>
        <div className={`visual-input${videoSize ? ' video-labels' : ''}`} style={videoSize ? { aspectRatio: `${videoSize.width}/${videoSize.height}` } : undefined}>
          {isImage ? <img alt="本地待识别图像" ref={image} src={url || undefined} /> :
            <video ref={video} src={url || undefined} muted={camera} controls={!camera} playsInline
              onPlaying={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)}
              onLoadedMetadata={event => setVideoSize({ width: event.currentTarget.videoWidth, height: event.currentTarget.videoHeight })}
              onError={() => setError('浏览器无法播放该视频。请使用 H.264 MP4，或在并排对比中上传并转码。')} />}
          {videoSize && <canvas ref={inputOverlay} className="overlay" width={videoSize.width} height={videoSize.height}
            aria-label="视频实时识别框" />}
        </div>
      </section>
      <section className="panel picture">
        <div className="panel-title"><div><h2>线上识别画面</h2><p data-testid="online-result">{preview ? `${preview.model} · ${preview.boxes.length} 个目标 · ${fixed(preview.latency_ms, 1)} ms` : '等待画面推理'}</p></div></div>
        {preview ? <div className="visual-input"><canvas ref={output} width={preview.width} height={preview.height} aria-label="推理画面和框" /></div> :
          <div className="empty">播放视频或点击识别当前画面。</div>}
        <div className="picture-foot"><span>绿色实线 · 线上模型</span><span>{preview && !isImage
          ? clip ? `采集 ${dateTime(clip.captured[clipFrame(preview.timestamp)])}` : `${fixed(preview.timestamp, 2)} s` : ''}
          {labelCount !== undefined ? ` · CVAT 第 ${frameIndex} 帧 · ${labelCount} 个参考标注` : ''}</span></div>
      </section>
    </div>
    <RecentResults rows={results} />
  </>;
}
