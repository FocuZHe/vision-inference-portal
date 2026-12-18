import { useEffect, useRef, useState } from 'react';
import { errorText, fixed, request } from './api';

type Interval = {
  type: string; startTimeS: number; endTimeS: number; status: 'suspected' | 'confirmed'; evidenceTimeS: number | null;
};
type Analysis = {
  model: string; pipeline: string; video: { duration: number }; score: number | null; status: 'scored' | 'rejected';
  intervals: Interval[]; limitations: string[]; processing_ms: number;
};
const types: Record<string, string> = {
  blur: '模糊', dark: '过暗', overexposed: '过曝', freeze_suspected: '疑似冻结', decode_error: '解码异常',
};
const clock = (value: number) => `${String(Math.floor(value / 60)).padStart(2, '0')}:${fixed(value % 60, 2).padStart(5, '0')}`;
const label = (event: Interval) => types[event.type] ?? event.type;

export function QualityPreview() {
  const video = useRef<HTMLVideoElement>(null);
  const pending = useRef<AbortController>(null);
  const [file, setFile] = useState<{ input?: Blob; name: string }>();
  const [url, setUrl] = useState('');
  const [result, setResult] = useState<Analysis>();
  const [task, setTask] = useState<'analysis'>();
  const [error, setError] = useState('');
  const [time, setTime] = useState(0);
  const [mediaError, setMediaError] = useState('');
  useEffect(() => () => pending.current?.abort(), []);
  useEffect(() => {
    setTime(0); setMediaError('');
    if (!file?.input) { setUrl(''); return; }
    const object = URL.createObjectURL(file.input);
    setUrl(object);
    return () => URL.revokeObjectURL(object);
  }, [file]);

  function choose(input?: File) {
    if (!input) return;

    pending.current?.abort();
    setTask(undefined); setError(''); setResult(undefined); setFile(undefined);
    if (!/\.mp4$/i.test(input.name) && input.type !== 'video/mp4') { setError('请选择 MP4 原视频。'); return; }
    if (input.size > 16 * 1024 ** 2) { setError('视频超出 16 MiB。'); return; }
    setFile({ input, name: input.name,  });
  }

  async function analyze() {
    if (!file) return;
    const controller = new AbortController();
    pending.current = controller;
    setTask('analysis'); setError(''); setResult(undefined);
    try {
      const input = file.input;
      if (!input) throw new Error('请选择视频。');
      const analysis = await request<Analysis>('/visual/quality', {
        method: 'POST', headers: { 'Content-Type': 'video/mp4' }, body: input, signal: controller.signal,
      });
      if (!controller.signal.aborted) setResult(analysis);
    } catch (e) { if (!controller.signal.aborted) setError(errorText(e)); }
    finally { if (!controller.signal.aborted) setTask(undefined); }
  }

  function seek(seconds: number) {
    const player = video.current;
    if (player && Number.isFinite(player.duration)) {
      player.pause();
      player.currentTime = Math.min(Math.max(0, seconds), player.duration);
      setTime(player.currentTime);
    }
  }
  const playbackUrl = url;
  const duration = result?.video.duration ?? 0;
  const active = (event: Interval) => event.startTimeS <= time && time <= event.endTimeS;
  const percentage = (seconds: number) => duration > 0 ? Math.max(0, Math.min(100, seconds / duration * 100)) : 0;
  return <>
    <header className="page-head"><div><h1>视频分拣</h1><p>用线上画质与异常模型分析可见光原视频，按时间查看异常证据。</p></div><a href="#visual">目标识别</a></header>
    <section className="panel visual-toolbar">
      <label>选择可见光原视频<input type="file" accept="video/mp4,.mp4" onChange={event => choose(event.target.files?.[0])} /></label>
      <button className="primary" disabled={!file || Boolean(task)} onClick={() => void analyze()}>{task === 'analysis' ? '正在分析…' : '运行视频分拣'}</button>
      <span className="quality-limit">H.264 MP4 · 最长 30 秒 · 最大 16 MiB</span>
    </section>
    {error && <p className="notice error" role="alert">{error}</p>}
    <div className="quality-grid">
      <section className="panel">
        <div className="panel-title"><div><h2>视频预览</h2><p>{file ? file.name : task ? '正在加载视频…' : '选择视频素材'}</p></div></div>
        {mediaError && <p className="notice error">{mediaError}</p>}
        {playbackUrl ? <div className="visual-input"><video key={playbackUrl} src={playbackUrl} ref={video} controls playsInline preload="metadata"
          onTimeUpdate={event => setTime(event.currentTarget.currentTime)}
          onError={() => setMediaError('浏览器无法播放此视频。')} /></div> : <p className="empty">等待视频素材。</p>}
        {result && duration > 0 && <div className="quality-timeline">
          <div className="play-state"><b>{clock(time)}</b><span>{result.intervals.filter(active).map(e => (e.status === 'confirmed' ? '已确认' : '疑似') + ' · ' + label(e)).join('、') || '当前时刻无异常标记'}</span></div>
          <div className="quality-track" aria-label="异常时间轴">
            {result.intervals.map((event, index) => <button key={index}
              style={{ left: `${percentage(event.startTimeS)}%`, width: `${percentage(event.endTimeS) - percentage(event.startTimeS)}%` }}
              className={event.status} aria-label={`${label(event)} ${clock(event.startTimeS)} 至 ${clock(event.endTimeS)}`}
              onClick={() => seek(event.evidenceTimeS ?? event.startTimeS)} />)}
            <i style={{ left: `${percentage(time)}%` }} />
          </div>
          <div className="quality-times"><span>00:00.00</span><span>{clock(time)} / {clock(duration)}</span></div>
        </div>}
      </section>
      <section className="panel">
        <div className="panel-title"><div><h2>分拣结果</h2><p>{result?.pipeline ?? '画质评分与视频异常'}</p></div>
          {result && <span className="pill neutral">{result.status === 'scored' ? '已评分' : '评分被拒绝'}</span>}</div>
        {result ? <>
          <div className="quality-score"><span>画质评分</span><strong>{result.score == null ? '—' : fixed(result.score * 100, 1)} <small>/ 100</small></strong>
            {result.score != null && <meter min={0} max={1} value={result.score} aria-label="画质评分" />}
            <p>{result.model} · {result.intervals.length} 个异常区间 · 服务处理 {result.processing_ms} ms</p></div>
          {!!result.intervals.length && <div className="quality-events">
            {result.intervals.map((event, index) => <button key={index} className={active(event) ? 'active' : undefined}
              onClick={() => seek(event.evidenceTimeS ?? event.startTimeS)}>
              <span><b>{label(event)}</b><small>{event.status === 'confirmed' ? '已确认' : '疑似'} · {clock(event.startTimeS)}–{clock(event.endTimeS)}</small></span>
              <span>跳到证据时间</span>
            </button>)}
          </div>}
          {!result.intervals.length && <p className="empty">此视频未返回异常区间。</p>}
          {!!result.limitations.length && <details className="quality-limitations"><summary>模型适用范围</summary><ul>{result.limitations.map(value => <li key={value}>{value}</li>)}</ul></details>}
        </> : <p className="empty">{task === 'analysis' ? '线上模型正在分析视频。' : '点击「运行视频分拣」查看结果。'}</p>}
      </section>
    </div>
  </>;
}
