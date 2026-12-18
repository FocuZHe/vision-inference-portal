import { modelQuery, usePreviewModel } from './preview-model';
import { useEffect, useRef, useState } from 'react';
import { API, dateTime, errorText, fixed, request } from './api';
import { drawBoxes, scaleBoxes, type Box } from './annotations';

export type Prediction = { width: number; height: number; model: string; latency_ms: number; boxes: Box[] };
export type PlatformFrame = {
  id: string; camera: string; captured_at: string; received_at: string; sequence: number;
  epoch: number; pts_ms: number | null; width: number; height: number; platform_boxes: Box[]; ground_truth: Box[];
};
type PlatformSnapshot = {
  platform_online: boolean; alerts_available: boolean; truth_labels: number | null; archived_records: number | null;
  unreadable_indexes: number; frames: PlatformFrame[]; observed_at: string; preview_model: string;
  sources?: { camera: string; kind: string | null; state: string | null }[];
};

export function feedName(camera: string) {
  const prefix = camera.includes('-inf-') ? '红外' : camera.includes('-vis-') ? '可见光' : '光学';
  return `${prefix} · ${camera.split('-').slice(-3).join('-')}`;
}
export const isFresh = (frame?: PlatformFrame) => !!frame && Date.now() - Date.parse(frame.received_at) < 20_000;
export const frameKey = (frame: PlatformFrame) => `${frame.camera}-${frame.epoch}-${frame.sequence}`;

export function usePlatform(live = false) {
  const [data, setData] = useState<PlatformSnapshot>();
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      let interval = 5000;
      try {
        const snapshot = await request<PlatformSnapshot>('/visual/platform?per_channel=1', { signal: controller.signal });
        if (live && snapshot.frames.some(isFresh)) interval = Math.max(1600, (snapshot.sources?.length ?? snapshot.frames.length) * 780);
        setData(snapshot); setError('');
      } catch (e) { if (!controller.signal.aborted) setError(errorText(e)); }
      if (!controller.signal.aborted) timer = setTimeout(refresh, interval);
    }
    void refresh();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [live]);
  return { data, error };
}

export function PlatformOverview() {
  const { data, error } = usePlatform();
  const cameras = new Set(data?.frames.map(frame => frame.camera));
  return <section className="panel">
    <div className="panel-title"><div><h2>平台光学帧日志</h2><p>按时间检索可见光和红外记录，回看留存原图及识别结果。</p></div><a href="#platform">浏览平台日志</a></div>
    {error && <p className="notice error">{error}</p>}
    {data && <div className="details">
      <div><span>日志来源</span><b>{cameras.size} 路光学索引</b></div>
      <div><span>平台已记录</span><b>{data.archived_records?.toLocaleString() ?? '—'} 帧</b></div>
      <div><span>最近收帧 · 香港时间</span><b>{dateTime(data.frames[0]?.received_at)}</b></div>
      <div><span>当前画面来源</span><b>{isFresh(data.frames[0]) ? '平台正在更新' : data.frames.length ? '历史帧 · 暂无新帧' : '等待索引'}</b></div>
    </div>}
  </section>;
}

export function PlatformPicture({ frame, alertsAvailable, autoDetect, onSettled, onPrediction, autoDelay = 60 }: {
  frame: PlatformFrame; alertsAvailable: boolean; autoDetect: boolean; onSettled?: () => void;
  onPrediction?: (prediction: Prediction) => void; autoDelay?: number;
}) {
  const { model } = usePreviewModel();
  const [prediction, setPrediction] = useState<Prediction>();
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [imageState, setImageState] = useState<'loading' | 'ready' | 'failed'>('loading');
  const [inferenceDone, setInferenceDone] = useState(false);
  const [showAlerts, setShowAlerts] = useState(true);
  const canvas = useRef<HTMLCanvasElement>(null);
  const pending = useRef<AbortController>(null);
  useEffect(() => () => pending.current?.abort(), []);
  useEffect(() => {
    const ctx = canvas.current?.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, frame.width, frame.height);
    if (prediction) drawBoxes(ctx, scaleBoxes(prediction.boxes, frame.width / prediction.width, frame.height / prediction.height), '#76efb1');
    if (showAlerts) drawBoxes(ctx, scaleBoxes(frame.platform_boxes, frame.width, frame.height), '#fac48b', true);
  }, [frame, prediction, showAlerts]);
  async function run() {
    pending.current?.abort();
    setPrediction(undefined); setBusy(true); setError(''); setInferenceDone(false);
    const controller = new AbortController();
    pending.current = controller;
    try {
      const result = await request<Prediction>(`/visual/platform/${frame.id}/preview` + modelQuery(model), { method: 'POST', signal: controller.signal });
      if (!controller.signal.aborted) { setPrediction(result); onPrediction?.(result); }
    }
    catch (e) { if (!controller.signal.aborted) setError(errorText(e)); }
    finally { if (!controller.signal.aborted) { setBusy(false); setInferenceDone(true); } }
  }
  useEffect(() => {
    if (!autoDetect || imageState !== 'ready') return;
    const timer = setTimeout(() => void run(), autoDelay);
    return () => clearTimeout(timer);
  }, [autoDetect, frame.id, imageState, autoDelay, model]);
  useEffect(() => {
    if (imageState === 'failed' || (imageState === 'ready' && (!autoDetect || inferenceDone))) onSettled?.();
  }, [imageState, autoDetect, inferenceDone, onSettled]);
  return <section className="panel picture">
    <div className="panel-title"><div><h2>平台原始画面</h2><p>{dateTime(frame.captured_at)} · 第 {frame.sequence} 帧 · {frame.width} × {frame.height}</p></div><button className="primary" disabled={busy || imageState !== 'ready'} onClick={run}>{busy ? '识别中…' : '用线上模型识别此帧'}</button></div>
    {error && <p className="notice error" role="alert">{error}</p>}
    <div className="picture-stage visual-stage" style={{ aspectRatio: `${frame.width}/${frame.height}` }}>
      <img alt="从平台采集日志关联的原图" src={`${API}/visual/platform/${frame.id}/media`} onLoad={() => setImageState('ready')}
        onError={() => { setImageState('failed'); setError('原图已被平台清理或暂不可读取，请选择另一帧。'); }} />
      <canvas className="overlay" ref={canvas} width={frame.width} height={frame.height} />
    </div>
    <div className="picture-foot"><span>绿色实线 · 线上模型</span>
      <label className="inline-label"><input type="checkbox" checked={showAlerts} onChange={event => setShowAlerts(event.target.checked)} />橙色虚线 · 平台记录框</label>
      <span>{alertsAvailable ? `记录框 ${frame.platform_boxes.length}` : '平台检测日志暂不可读'} · 真值框 {frame.ground_truth.length} · {prediction ? `${prediction.model} · ${prediction.boxes.length} 个目标 · ${fixed(prediction.latency_ms, 1)} ms` : '尚未重新识别'}</span>
    </div>
  </section>;
}
