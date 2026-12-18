import { useEffect, useRef, useState } from 'react';
import { useDatasetCatalog, type Member } from './dataset-catalog';
import { API, errorText, fixed, newRequestId, post, request, type BenchmarkMetrics, type Job, type Model, type Sample } from './api';
import { drawBoxes, scoreBoxes, type Box, type GroundTruth } from './annotations';

type Detection = Box & { confidence: number };
type Frame = { index: number; pts_ms: number; left: Detection[]; right: Detection[]; left_ms?: number; right_ms?: number };
interface Result {
  kind: 'image' | 'video'; backend: string; precision: string; left_model: string; right_model: string;
  left_input?: number; right_input?: number;
  media: { width: number; height: number; fps: number | null; frame_count: number };
  inference_stride: number; frames: Frame[];
}
const sources: Record<Sample['source'], string> = { upload: '上传', historical: '历史', fixture: '固定夹具', sampled: '抽样' };
const marks = { correct: '正确', false_positive: '误报', false_negative: '漏报' } as const;
type Mark = keyof typeof marks;
const exposure = 'model-b-exposure-960-epoch20';
const mixed = 'model-b-d052-mixed-960-epoch20';
const modelNames: Record<string, string> = {
  [exposure]: '模型 B · 曝光增强版', [mixed]: '模型 B · D052 混合版',
  'yolo11n-dut-new': 'YOLO11n · 微调版', 'yolo11n-dut-old': 'YOLO11n · 基线版',
};
const nameOf = (id: string) => modelNames[id] ?? id;

export async function uploadSample(file: File): Promise<Sample> {
  const kind = /^image\/(jpeg|png|webp)$/.test(file.type) || /\.(jpg|jpeg|png|webp)$/i.test(file.name) ? 'image' : 'video';
  return request<Sample>(`/samples?${new URLSearchParams({ name: file.name, kind })}`, {
    method: 'POST', body: file, headers: { 'Content-Type': 'application/octet-stream' },
  });
}

function paint(canvas: HTMLCanvasElement | null, boxes: Box[], color: string, video?: HTMLVideoElement) {
  const context = canvas?.getContext('2d');
  if (!canvas || !context) return;
  context.clearRect(0, 0, canvas.width, canvas.height);
  if (video && video.readyState >= 2) context.drawImage(video, 0, 0, canvas.width, canvas.height);
  drawBoxes(context, boxes, color);
}

function Player({ job, sampleName, dataset }: { job: Job<Result> & { result: Result }; sampleName: string; dataset: string }) {
  const result = job.result;
  const video = useRef<HTMLVideoElement>(null);
  const left = useRef<HTMLCanvasElement>(null);
  const right = useRef<HTMLCanvasElement>(null);
  const [index, setIndex] = useState(0);
  const [markStatus, setMarkStatus] = useState('');
  const [playbackError, setPlaybackError] = useState('');
  const [labels, setLabels] = useState<GroundTruth[]>([]);
  const { width, height, frame_count, fps } = result.media;
  const frame = result.frames[Math.min(Math.floor(index / result.inference_stride), result.frames.length - 1)];
  const isVideo = result.kind === 'video';
  const imageUrl = `${API}/samples/${job.payload.sample_id}/media`;
  const truth = labels.find(row => row.dataset_id === dataset) ?? labels[0];

  useEffect(() => {
    if (isVideo) return;
    const controller = new AbortController();
    request<GroundTruth[]>(`/samples/${job.payload.sample_id}/ground-truth`, { signal: controller.signal })
      .then(rows => { if (!controller.signal.aborted) setLabels(rows); })
      .catch(() => {});
    return () => controller.abort();
  }, [isVideo, job.payload.sample_id]);

  useEffect(() => {
    const media = video.current;
    const show = (time: number) => {
      const frameIndex = isVideo ? Math.max(0, Math.min(frame_count - 1, Math.floor(time * (fps ?? 25) + 0.001))) : 0;
      const boxes = result.frames[Math.min(Math.floor(frameIndex / result.inference_stride), result.frames.length - 1)];
      paint(left.current, boxes.left, '#83e6ba');
      paint(right.current, boxes.right, '#fac48b', media ?? undefined);
      setIndex(frameIndex);
    };
    if (!media) { show(0); return; }
    let callback = 0;
    let fallback = 0;
    const supportsFrame = typeof media.requestVideoFrameCallback === 'function';
    const render = () => show(media.currentTime);
    if (supportsFrame) {
      const onFrame: VideoFrameRequestCallback = (_now, metadata) => {
        show(metadata.mediaTime);
        callback = media.requestVideoFrameCallback(onFrame);
      };
      callback = media.requestVideoFrameCallback(onFrame);
    } else {
      const tick = () => { if (!media.paused) render(); fallback = requestAnimationFrame(tick); };
      fallback = requestAnimationFrame(tick);
    }
    for (const name of ['loadeddata', 'seeked', 'pause']) media.addEventListener(name, render);
    render();
    return () => {
      if (supportsFrame) media.cancelVideoFrameCallback(callback);
      else cancelAnimationFrame(fallback);
      for (const name of ['loadeddata', 'seeked', 'pause']) media.removeEventListener(name, render);
    };
  }, [result, isVideo, fps, frame_count]);

  function seek(target: number) {
    if (video.current && fps) {
      video.current.pause();
      video.current.currentTime = Math.max(0, Math.min(frame_count - 1, target)) / fps;
    }
  }
  async function review(model: string, mark: Mark) {
    try {
      await post('/annotations', { sample_id: job.payload.sample_id, frame_index: frame.index, model_id: model, mark });
      setMarkStatus(`已记录 ${model} · 第 ${frame.index + 1} 帧 · ${marks[mark]}`);
    } catch (error) { setMarkStatus(errorText(error)); }
  }

  const leftScores = frame.left.map(box => box.confidence);
  const rightScores = frame.right.map(box => box.confidence);
  const countDifference = frame.right.length - frame.left.length;
  return <>
    <div className="media-controls panel">
      <span><b>{sampleName || '当前样本'}</b>{isVideo && ` · 第 ${index + 1} / ${frame_count} 帧 · ${fixed(index / (fps ?? 25), 2)} s`}</span>
      {isVideo && index !== frame.index && <span>显示第 {frame.index + 1} 帧的检测框</span>}
      {isVideo && <div><button onClick={() => seek(index - 1)}>上一帧</button><button onClick={() => seek(index + 1)}>下一帧</button></div>}
    </div>
    {playbackError && <p className="notice error" role="alert">{playbackError}</p>}
    <div className="comparison-grid">
      {(['left', 'right'] as const).map(side => {
        const model = side === 'left' ? result.left_model : result.right_model;
        const size = side === 'left' ? result.left_input : result.right_input;
        const score = truth && scoreBoxes(frame[side], truth, width, height);
        return <section className={`panel picture compare-${side}`} key={side}>
        <div className="panel-title"><div><h2>{nameOf(model)}</h2><p>{model}{size && ` · ${size}×${size}`}</p></div><strong>{frame[side].length} 个检测框</strong></div>
        <div className="picture-stage" style={{ aspectRatio: `${width}/${height}` }}>
          {isVideo && side === 'left' && <video ref={video} controls playsInline preload="auto" src={`${API}/comparisons/${job.id}/media`} onError={() => setPlaybackError('标准化视频暂不可播放。')} />}
          {!isVideo && <img src={imageUrl} alt="当前对比样本" onError={() => setPlaybackError('样本图像暂不可读取。')} />}
          <canvas className="overlay" ref={side === 'left' ? left : right} width={width} height={height} />
        </div>
        <div className="picture-foot">{score && <span className="compare-score">匹配 {score.matched} · 漏检 {score.missed} · 未匹配检测框 {score.extra}</span>}
          <div aria-label={`${nameOf(model)}人工复核`}>{Object.entries(marks).map(([key, value]) =>
          <button key={key} onClick={() => review(model, key as Mark)}>{value}</button>)}</div></div>
      </section>})}
    </div>
    <section className="panel"><div className="panel-title"><div><h2>检测差异</h2>{truth && <p>{truth.name} · 原始标注 {truth.boxes.length} 个 · 匹配阈值 IoU 0.50</p>}</div></div>
      <div className="details">
        <div><span>检测框差值 · 右减左</span><b>{countDifference > 0 ? '+' : ''}{countDifference}</b></div>
        <div><span>最高置信度 · 左侧</span><b>{leftScores.length ? `${fixed(Math.max(...leftScores) * 100, 1)}%` : '无检测框'}</b></div>
        <div><span>最高置信度 · 右侧</span><b>{rightScores.length ? `${fixed(Math.max(...rightScores) * 100, 1)}%` : '无检测框'}</b></div>
        <div><span>本帧 CPU 耗时 · 左 / 右</span><b>{frame.left_ms == null || frame.right_ms == null ? '—' : `${fixed(frame.left_ms, 1)} / ${fixed(frame.right_ms, 1)} ms`}</b></div>
      </div>
      {markStatus && <p className="notice" role="status">{markStatus}</p>}
    </section>
  </>;
}

export function Compare({ models }: { models: Model[] }) {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [sample, setSample] = useState('');
  const { datasets, error: catalogError } = useDatasetCatalog();
  const [selectedDataset, setSelectedDataset] = useState('');
  const dataset = selectedDataset || datasets[0]?.id || '';
  const [members, setMembers] = useState<Member[]>([]);
  const [offset, setOffset] = useState(0);
  const [left, setLeft] = useState('');
  const [right, setRight] = useState('');
  const [job, setJob] = useState<Job<Result>>();
  const [jobId, setJobId] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [performance, setPerformance] = useState<{ left_metrics: BenchmarkMetrics; right_metrics: BenchmarkMetrics }>();
  const [performanceError, setPerformanceError] = useState('');
  const gpuRequest = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    request<Sample[]>('/samples?limit=500', { signal: controller.signal }).then(setSamples).catch(e => { if (!controller.signal.aborted) setError(errorText(e)); });
    return () => controller.abort();
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    setMembers([]); setOffset(0);
    if (dataset) request<Member[]>('/datasets/' + dataset + '/samples', { signal: controller.signal }).then(rows => {
      if (controller.signal.aborted) return;
      setMembers(rows); setSample(current => current || rows[0]?.id || '');
    }).catch(e => { if (!controller.signal.aborted) setError(errorText(e)); });
    return () => controller.abort();
  }, [dataset]);
  useEffect(() => {
    if (!jobId) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const poll = () => {
      request<Job<Result>>(`/comparisons/${jobId}`).then(data => {
        if (stopped) return;
        setJob(data);
        if (data.status === 'queued' || data.status === 'running') timer = setTimeout(poll, 1000);
      }).catch(e => { if (!stopped) setError(errorText(e)); });
    };
    poll();
    return () => { stopped = true; clearTimeout(timer); };
  }, [jobId]);

  async function upload(file?: File) {
    if (!file) return;
    setBusy(true); setError('');
    try {
      const item = await uploadSample(file);
      setSamples(rows => [item, ...rows.filter(row => row.id !== item.id)]);
      setSample(item.id);
    } catch (error) { setError(errorText(error)); }
    finally { setBusy(false); }
  }
  async function compare(sampleId = sample) {
    setBusy(true); setError('');
    try {
      const accepted = await request<{ id: string; status: string }>('/comparisons', {
        method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': newRequestId() },
        body: JSON.stringify({ sample_id: sampleId, left_model: left, right_model: right }),
      });
      if (jobId !== accepted.id) { setJob(undefined); setJobId(accepted.id); }
    } catch (error) { setError(errorText(error)); }
    finally { setBusy(false); }
  }
  const options = models.filter(model => model.family === 'detection' && model.artifact_ref);
  const latestPair = options.some(row => row.model_id === exposure) && options.some(row => row.model_id === mixed);
  const canCompare = !busy && !!left && !!right && left !== right && job?.status !== 'running' && job?.status !== 'queued';
  const hasBenchmarks = [left, right].every(id => options.some(row => row.model_id === id && row.batch_ref));
  const sampleName = members.find(row => row.id === sample)?.display_name ?? samples.find(row => row.id === sample)?.display_name ?? '';
  useEffect(() => {
    setPerformance(undefined);
    setPerformanceError('');
    return () => gpuRequest.current?.abort();
  }, [left, right]);
  useEffect(() => {
    const ids = models.filter(row => row.family === 'detection' && row.artifact_ref).map(row => row.model_id);
    if (ids.length < 2) return;
    const first = latestPair ? exposure : ids.includes('yolo11n-dut-old') ? 'yolo11n-dut-old' : ids[0];
    const second = latestPair ? mixed : ids.includes('yolo11n-dut-new') && first !== 'yolo11n-dut-new' ? 'yolo11n-dut-new' : ids.find(id => id !== first)!;
    setLeft(current => ids.includes(current) ? current : first);
    setRight(current => ids.includes(current) ? current : second);
  }, [models, latestPair]);
  async function compareGPU() {
    gpuRequest.current?.abort();
    const controller = new AbortController();
    gpuRequest.current = controller;
    setPerformanceError('');
    try {
      const result = await request<{ left_metrics: BenchmarkMetrics; right_metrics: BenchmarkMetrics }>(
        `/benchmarks/compare?${new URLSearchParams({ left, right })}`, { signal: controller.signal },
      );
      if (!controller.signal.aborted) setPerformance(result);
    } catch (error) { if (!controller.signal.aborted) setPerformanceError(errorText(error)); }
  }
  return <>
    <header className="page-head"><div><h1>新旧模型对比</h1><p>同一份图片或视频，两版模型并排推理。</p></div></header>
    <section className="panel setup"><div className="panel-title"><div><h2>选择模型与样本</h2><p>点击样图直接对比。也可上传图片或不超过 30 秒、50 MiB 的视频。</p></div><label className="button upload">上传样本<input type="file" accept="image/jpeg,image/png,image/webp,video/*,.avi,.ts,.h265" onChange={e => upload(e.currentTarget.files?.[0])} disabled={busy} /></label></div>
      <div className="compare-choices">
        <label>左侧版本<select value={left} onChange={e => setLeft(e.target.value)}><option value="">选择版本</option>{options.map(row => <option key={row.model_id} value={row.model_id}>{nameOf(row.model_id)}</option>)}</select></label>
        <button type="button" aria-label="交换左右模型" onClick={() => { setLeft(right); setRight(left); }} disabled={!left || !right || left === right}>交换 ↔</button>
        <label>右侧版本<select value={right} onChange={e => setRight(e.target.value)}><option value="">选择版本</option>{options.map(row => <option key={row.model_id} value={row.model_id}>{nameOf(row.model_id)}</option>)}</select></label>
        {latestPair && <button type="button" onClick={() => { setLeft(exposure); setRight(mixed); }}>曝光增强版 / D052 混合版</button>}
      </div>
      {catalogError && <p className="notice error">{catalogError}</p>}
      <div className="visual-toolbar"><label>对比样图库 <select value={dataset} onChange={e => { setSelectedDataset(e.target.value); setSample(''); }}>{datasets.map(row => <option key={row.id} value={row.id}>{row.name} · {row.images} 张</option>)}</select></label>
        {members.length > 6 && <><button disabled={offset === 0} onClick={() => setOffset(n => n - 6)}>上一组</button>
        <span>{offset + 1}–{Math.min(offset + 6, members.length)} / {members.length}</span><button disabled={offset + 6 >= members.length} onClick={() => setOffset(n => n + 6)}>下一组</button></>}</div>
      <div className="filmstrip" aria-label="选择样图并比较">{members.slice(offset, offset + 6).map(row =>
        <button key={row.id} disabled={!canCompare} aria-pressed={sample === row.id}
          onClick={() => { setSample(row.id); void compare(row.id); }}>
          <img src={`${API}/samples/${row.id}/media`} alt="" loading="lazy" /><span>{row.display_name}</span>
        </button>)}</div>
      <div className="form-grid compare-sample-form">
        <label>样本<select value={sample} onChange={e => setSample(e.target.value)}><option value="">选择样本</option>{members.filter(row => !samples.some(item => item.id === row.id)).map(row => <option key={row.id} value={row.id}>{row.display_name}</option>)}{samples.map(row => <option key={row.id} value={row.id}>{row.display_name} · {sources[row.source]}</option>)}</select></label>
        <button className="primary" disabled={!sample || !canCompare} onClick={() => void compare()}>开始对比</button>
      </div>
    </section>
    {error && <p className="notice error" role="alert">{error}</p>}
    {job?.status === 'failed' && <p className="notice error" role="alert">{job.error ?? '对比任务失败。'}</p>}
    {(jobId && !job || job?.status === 'queued' || job?.status === 'running') && <p className="notice" role="status">{job?.status === 'running' ? '正在准备媒体并运行两个模型…' : '已提交，等候后台工作进程。'}</p>}
    {job?.result && job.status === 'succeeded' && job.payload.sample_id === sample && job.result.left_model === left && job.result.right_model === right && <Player key={job.id} job={{ ...job, result: job.result }} sampleName={sampleName} dataset={dataset} />}
    {hasBenchmarks && <section className="panel"><div className="panel-title"><div><h2>GPU 基准对照</h2><p>同一测试夹具与环境下的已验收结果。</p></div>
      <button disabled={!left || !right || left === right} onClick={compareGPU}>查看 GPU 基准</button></div>
      {performanceError && <p className="notice">{performanceError}</p>}
      {performance && <div className="table-wrap"><table><thead><tr><th>指标</th><th>{left}</th><th>{right}</th><th>右侧减左侧</th></tr></thead><tbody>
        {([['p95Ms','单帧 P95','ms'],['p99Ms','单帧 P99','ms'],['batchP95Ms','8 帧 P95','ms'],['batchP99Ms','8 帧 P99','ms'],
          ['batch8Throughput','8 帧吞吐','帧/s'],['batchThroughputRatio','平均吞吐比','×'],
          ['batchP95Speedup','P95 加速比','×'],['batchP99Speedup','P99 加速比','×']] as const).map(([key, label, unit]) => {
          const leftValue = performance.left_metrics[key];
          const rightValue = performance.right_metrics[key];
          const format = (value: number | null) => value == null ? '—' : `${fixed(value, unit === '×' ? 3 : 2)} ${unit}`;
          return <tr key={key}><td>{label}</td><td>{format(leftValue)}</td><td>{format(rightValue)}</td>
            <td>{format(leftValue == null || rightValue == null ? null : rightValue - leftValue)}</td></tr>;
        })}
      </tbody></table></div>}
    </section>}
  </>;
}
