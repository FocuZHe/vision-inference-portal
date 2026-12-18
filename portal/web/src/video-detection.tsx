import { useEffect, useRef, useState } from 'react';
import { errorText, fixed, request, requestResponse } from './api';
import { drawBoxes, type Box } from './annotations';
import { usePreviewModel } from './preview-model';

type Source = { id: string; label: string; protocol: string };
type VideoOptions = { enabled: boolean; sources: Source[] };
type VideoFrame = {
  type: 'frame'; frame: number; pts_ms: number | null; image: string; boxes: Box[]; model: string;
  batch_size: number; batch_ms: number; processing_fps: number; media_fps: number | null;
};
type VideoEvent = VideoFrame
  | { type: 'end'; processed: number; reason: 'file_completed' | 'stream_ended' }
  | { type: 'error'; message: string };

async function readResults(response: Response, handle: (event: VideoEvent) => void) {
  if (!response.body) throw new Error('浏览器无法读取检测结果。');
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const lines = (buffer + value).split('\n');
      buffer = lines.pop() ?? '';
      for (const line of lines) if (line) handle(JSON.parse(line) as VideoEvent);
    }
    if (buffer) throw new Error('视频检测结果传输不完整。');
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

export function VideoDetection() {
  const { model } = usePreviewModel();
  const [options, setOptions] = useState<VideoOptions>();
  const [source, setSource] = useState('');
  const [file, setFile] = useState<File>();
  const [frame, setFrame] = useState<VideoFrame>();
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [running, setRunning] = useState(false);
  const session = useRef<AbortController | null>(null);
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const controller = new AbortController();
    request<VideoOptions>('/visual/video-detection', { signal: controller.signal })
      .then(setOptions).catch(e => { if (!controller.signal.aborted) setError(errorText(e)); });
    return () => { controller.abort(); session.current?.abort(); };
  }, []);

  useEffect(() => {
    if (!frame) return;
    const image = new Image();
    image.onload = () => {
      const view = canvas.current;
      const context = view?.getContext('2d');
      if (!view || !context) return;
      view.width = image.naturalWidth;
      view.height = image.naturalHeight;
      context.drawImage(image, 0, 0);
      drawBoxes(context, frame.boxes, '#76efb1');
    };
    image.src = 'data:image/jpeg;base64,' + frame.image;
    return () => { image.onload = null; };
  }, [frame]);

  async function start() {
    if (!model || (!source && !file) || session.current) return;
    const controller = new AbortController();
    session.current = controller;
    setRunning(true); setError(''); setFrame(undefined);
    setMessage(source ? '正在连接直播源…' : '正在上传完整视频…');
    let ended = false;
    try {
      const query = new URLSearchParams({ model_version: model });
      if (source) query.set('source', source);
      const response = await requestResponse('/visual/video-detection/run?' + query, {
        method: 'POST', signal: controller.signal, body: source ? undefined : file,
        headers: source ? undefined : { 'Content-Type': 'application/octet-stream' },
      });
      await readResults(response, event => {
        if (event.type === 'error') throw new Error(event.message);
        if (event.type === 'end') {
          ended = true;
          setMessage(event.reason === 'file_completed'
            ? `视频处理完成，共 ${event.processed.toLocaleString()} 帧。`
            : `直播源已结束，共处理 ${event.processed.toLocaleString()} 帧。`);
        } else {
          setFrame(event); setMessage('正在逐帧识别…');
        }
      });
      if (!ended) throw new Error('连接已断开，当前结果未完成。');
    } catch (problem) {
      if (controller.signal.aborted) setMessage('已停止检测。');
      else { setMessage('检测中断。'); setError(errorText(problem)); }
    } finally {
      session.current = null;
      setRunning(false);
    }
  }

  return <section className="panel">
    <div className="panel-title"><div><h2>完整视频与直播</h2><p>按视频顺序处理解码出的每一帧。</p></div></div>
    {options?.enabled === false && <p className="notice">服务器尚未启用视频逐帧检测。</p>}
    {options?.enabled && !options.sources.length && <p className="notice">服务器尚未登记 RTSP 或 HLS 直播源。</p>}
    <div className="visual-toolbar">
      <label>视频来源 <select value={source} onChange={event => setSource(event.target.value)} disabled={running}>
        <option value="">本地视频文件</option>
        {options?.sources.map(item => <option key={item.id} value={item.id}>{item.label}（{item.protocol}）</option>)}
      </select></label>
      {!source && <label>选择完整视频（最多 50 MiB） <input type="file" accept="video/*,.mkv,.avi,.ts"
        onChange={event => setFile(event.target.files?.[0])} disabled={running} /></label>}
      {running ? <button onClick={() => session.current?.abort()}>停止检测</button>
        : <button onClick={() => void start()} disabled={!options?.enabled || !model || (!source && !file)}>开始逐帧检测</button>}
    </div>
    {message && <p role="status">{message}</p>}
    {error && <p className="notice error" role="alert">{error}</p>}
    {frame && <>
      <div className="details">
        <div><span>已处理帧</span><b>{frame.frame.toLocaleString()}</b></div>
        <div><span>视频时间</span><b>{frame.pts_ms == null ? '—' : fixed(frame.pts_ms / 1000, 2) + ' s'}</b></div>
        <div><span>视频帧率 / 处理速度</span><b>{fixed(frame.media_fps, 1)} / {fixed(frame.processing_fps, 1)} 帧/s</b></div>
        <div><span>{frame.batch_size} 帧一批的服务耗时</span><b>{fixed(frame.batch_ms, 1)} ms</b></div>
      </div>
      {source && frame.media_fps != null && frame.frame >= 32 && frame.processing_fps + 0.5 < frame.media_fps
        && <p className="notice">处理速度低于视频帧率，直播预览可能滞后。</p>}
      <p>{frame.model} · 当前画面 {frame.boxes.length} 个目标</p>
      <canvas ref={canvas} aria-label="最新完成识别的画面" style={{ width: '100%', height: 'auto', display: 'block' }} />
    </>}
  </section>;
}
