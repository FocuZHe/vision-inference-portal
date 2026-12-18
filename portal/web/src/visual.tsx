import { PreviewModelPicker } from './preview-model';
import { useState } from 'react';
import { dateTime } from './api';
import { feedName, frameKey, isFresh, PlatformPicture, usePlatform } from './platform-media';
import { MediaViewer, RecentResults, type ResultRow } from './media-preview';
import { VideoDetection } from './video-detection';

function PlatformStreams() {
  const { data, error } = usePlatform(true);
  const [auto, setAuto] = useState(true);
  const [results, setResults] = useState<ResultRow[]>([]);
  const configured = new Map(data?.sources?.map(source => [source.camera, source]));
  const cameras = [...new Set([...configured.keys(), ...(data?.frames.map(frame => frame.camera) ?? [])])];
  const sources = cameras.map(camera => {
    const frame = data?.frames.find(row => row.camera === camera);
    const state = configured.get(camera)?.state;
    const available = ['subscribed_existing_relay', 'streaming', 'running'].includes(state ?? '') || !state;
    return { camera, frame, live: isFresh(frame) && available, waiting: state === 'source_unavailable_or_ambiguous' || state === 'catalog_unavailable' };
  });
  return <>
    <section className="panel">
      <div className="panel-title"><div><h2>平台实时通道</h2><p>{data ? `${sources.filter(source => source.live).length} / ${sources.length} 路收到实时帧` : '正在查询平台视频源…'}</p></div></div>
      <div className="visual-toolbar">
        <label className="inline-label"><input type="checkbox" checked={auto} onChange={event => setAuto(event.target.checked)} />自动识别新帧</label>
        <a className="button" href="#platform/capture">回看采集记录 →</a>
      </div>
    </section>
    {error && <p className="notice error" role="alert">{error}</p>}
    {!!sources.length && <div className="live-feed-grid">
      {sources.map(({ camera, frame, live, waiting }, index) => <div key={camera} className="live-feed">
        <section className="panel live-feed-status">
          <div><h2>{feedName(camera)}</h2><p>{frame ? `最近收帧 ${dateTime(frame.received_at)} · #${frame.sequence}` : '平台尚无可显示的帧'}</p></div>
          <span className={`pill ${live ? '' : 'neutral'}`}>{live ? '实时收帧' : waiting ? '拉流失败 · 等待重连' : '等待新帧'}</span>
        </section>
        {frame ? <PlatformPicture key={frameKey(frame)} frame={frame} alertsAvailable={Boolean(data?.alerts_available)}
          autoDetect={live && auto} autoDelay={60 + index * 760} onPrediction={result => {
            const key = frameKey(frame);
            setResults(previous => [{ key, source: feedName(camera), time: dateTime(frame.captured_at), result },
              ...previous.filter(row => row.key !== key)].slice(0, 20));
          }} /> : <section className="panel empty">等待平台视频输入</section>}
      </div>)}
    </div>}
    <RecentResults rows={results} />
  </>;
}

export function Visual() {
  const [mode, setMode] = useState<'platform' | 'video' | 'file' | 'camera'>('file');
  const [local, setLocal] = useState<{ files: File[]; version: number; selected: number }>();
  return <>
    <header className="page-head"><div><h1>实时识别</h1><p>选择画面来源，查看当前输入和本次识别结果。</p></div></header>
    <PreviewModelPicker />
    <div className="panel visual-toolbar">
      <button aria-pressed={mode === 'video'} onClick={() => setMode('video')}>完整视频 / 直播</button>
      <button aria-pressed={mode === 'platform'} onClick={() => setMode('platform')}>平台实时通道</button>
      <button aria-pressed={mode === 'file'} onClick={() => setMode('file')}>图片 / 视频预览</button>
      <button disabled={!window.isSecureContext} title={window.isSecureContext ? undefined : '本机摄像头需要 HTTPS'} aria-pressed={mode === 'camera'} onClick={() => setMode(mode === 'camera' ? 'platform' : 'camera')}>{mode === 'camera' ? '关闭摄像头' : '启用摄像头'}</button>
      {mode === 'file' && <>
        <label>选择图片或视频<input type="file" multiple accept="image/*,video/*,.mkv,.avi" onChange={event => {
          const files = Array.from(event.target.files ?? []);
          if (files.length) setLocal(current => ({ files, version: (current?.version ?? 0) + 1, selected: 0 }));
        }} /></label>
        {local && local.files.length > 1 && <div className="stepper">
          <button aria-label="上一个本地素材" onClick={() => setLocal({ ...local, selected: (local.selected + local.files.length - 1) % local.files.length })}>← 上一个</button>
          <button aria-label="下一个本地素材" onClick={() => setLocal({ ...local, selected: (local.selected + 1) % local.files.length })}>下一个 →</button>
        </div>}
        {local && local.files.length > 1 && <label>当前素材 · {local.files.length} 份<select value={local.selected} onChange={event => {
          setLocal({ ...local, selected: Number(event.target.value) });
        }}>{local.files.map((file, index) => <option key={index} value={index}>{index + 1}. {file.name}</option>)}</select></label>}
      </>}
    </div>
    {mode === 'video' && <VideoDetection />}
    {mode === 'platform' && <PlatformStreams />}
    {mode === 'camera' && <MediaViewer camera />}
    {mode === 'file' && local && <MediaViewer key={`${local.version}/${local.selected}`} file={local.files[local.selected]} camera={false} />}
  </>;
}
