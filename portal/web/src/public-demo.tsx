import { modelQuery, usePreviewModel } from './preview-model';

import { sha256 } from 'js-sha256';
import { useEffect, useMemo, useRef, useState } from 'react';
import { API, errorText, fixed, request, type Sample } from './api';
import { drawBoxes, scaleBoxes, scoreBoxes, type Box, type GroundTruth } from './annotations';
import type { Prediction } from './platform-media';

type Scene = 'ordinary' | 'low-light' | 'distractor';
type Photo = { id: string; key: string; display_name: string; scene: Scene; url: string; thumb: string; truth?: GroundTruth; source?: string; credit?: string };
type CatalogRow = Pick<GroundTruth, 'width' | 'height' | 'boxes'> & { id: string; title: string; source?: string; source_key?: string; credit?: string };
const sceneNames: Record<Scene, string> = { ordinary: '图片', 'low-light': '低光或逆光', distractor: '非无人机' };
const scenes = Object.keys(sceneNames) as Scene[];

const randomSeed = () => String(crypto.getRandomValues(new Uint32Array(1))[0]);

function rankPhotos(photos: Photo[], seed: string) {
  return photos.map(row => ({ row, rank: sha256(seed + '/' + row.key) }))
    .sort((a,b) => a.rank.localeCompare(b.rank)).map(item => item.row);
}

function mixPhotos(bank: Photo[], size: number, seed: string) {
  const minority = Math.round(size / 3);
  const quota = [size - 2 * minority, minority, minority];
  const ranked = rankPhotos(bank, seed + '/selection');
  const sampled = scenes.flatMap((scene, index) => ranked.filter(row => row.scene === scene).slice(0, quota[index]));
  const chosen = new Set(sampled.map(row => row.key));
  sampled.push(...ranked.filter(row => !chosen.has(row.key)).slice(0, size - sampled.length));
  return rankPhotos(sampled, seed + '/presentation');
}

export function PublicDemo() {
  const { model } = usePreviewModel();
  const [bank, setBank] = useState<Photo[]>([]);
  const [batch, setBatch] = useState(() => ({ size: 20, seed: randomSeed() }));
  const [size, setSize] = useState(20);
  const [seed, setSeed] = useState('');
  const [id, setId] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const controller = new AbortController();
    const signal = controller.signal;
    request<Sample[]>('/samples?limit=500', { signal }).then(rows => {
      const photos = rows.filter(row => row.kind === 'image').map(row => {
        const url = API + '/samples/' + row.id + '/media';
        return { ...row, source: undefined, key: row.id, scene: 'ordinary' as const, url, thumb: url };
      });
      setBank(photos);
    }).catch(e => { if (!signal.aborted) setError(errorText(e)); })
      .finally(() => { if (!signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, []);

  const examples = useMemo(() => mixPhotos(bank, batch.size, batch.seed), [bank, batch]);
  const selected = examples.find(row => row.id === id) ?? examples[0];
  const pos = examples.indexOf(selected);
  const start = Math.max(0, Math.floor(pos / 6) * 6);
  const move = (i: number) => setId(examples[(i + examples.length) % examples.length].id);
  function draw() {
    setId('');
    setBatch({ size, seed: seed.trim() || randomSeed() });
  }

  return <>
    <section className="panel random-draw">
      <div className="panel-title"><div><h2>随机样片展示</h2><p>从已上传的图片中抽取。可在新旧模型对比页上传样片。</p></div></div>
      <div className="visual-toolbar">
        <label>抽取张数 <select value={size} onChange={e => setSize(Number(e.target.value))}>{[10,15,20].map(n => <option key={n}>{n}</option>)}</select></label>
        <label>随机种子 <input aria-label="随机种子" value={seed} maxLength={20} placeholder="自动生成" onChange={e => setSeed(e.target.value.replace(/[^a-zA-Z0-9_-]/g,''))} /></label>
        <button className="primary" disabled={loading || !bank.length} onClick={draw}>随机抽取一批</button>
        {!!examples.length && <span>本批 {examples.length} 张 · 种子 <b>{batch.seed}</b></span>}
      </div>
      {!!examples.length && <p className="clip-credit">
        {scenes.map(scene => sceneNames[scene] + ' ' + examples.filter(row => row.scene === scene).length + ' 张').join(' · ')}
        <span>图库共 {bank.length} 张</span>
      </p>}
      <div className="filmstrip" aria-label="选择展示图片">{examples.slice(start, start + 6).map(row =>
        <button key={row.key} aria-pressed={row.id === selected?.id} onClick={() => setId(row.id)}>
          <img src={row.thumb} alt="" /><span>{row.display_name}<small>{sceneNames[row.scene]}</small></span>
        </button>)}</div>
      {selected && <div className="stepper">
        <button aria-label="上一张图片" onClick={() => move(pos - 1)}>← 上一张</button><span>{pos + 1} / {examples.length}</span>
        <button aria-label="下一张图片" onClick={() => move(pos + 1)}>下一张 →</button>
        {examples.length > 6 && <label>跳到 <select aria-label="跳到一组图片" value={start} onChange={e => move(Number(e.target.value))}>
          {examples.filter((_, i) => i % 6 === 0).map((row,i) => <option key={row.key} value={i*6}>{i*6+1}–{Math.min((i+1)*6,examples.length)}</option>)}</select></label>}
      </div>}
      {loading && <p className="empty">正在读取样片库…</p>}
    </section>
    {error && <p className="notice error" role="alert">{error}</p>}
    {selected && <Example key={selected.key + '/' + model} sample={selected} model={model} />}
  </>;
}


function Example({ sample, model }: { sample: Photo; model: string }) {
  const [media, setMedia] = useState<{ data: Blob; url: string }>();
  const truth = sample.truth;
  const [prediction, setPrediction] = useState<Prediction>();
  const [showModel, setShowModel] = useState(true);
  const [dimensions, setDimensions] = useState<{ width: number; height: number }>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const input = useRef<HTMLImageElement>(null);
  const overlay = useRef<HTMLCanvasElement>(null);
  const detail = useRef<HTMLCanvasElement>(null);
  const pending = useRef<AbortController>(null);

  useEffect(() => {
    const controller = new AbortController();
    let objectUrl = '';
    fetch(sample.url, { signal: controller.signal }).then(response => {
      if (!response.ok) throw new Error('无法读取样图');
      return response.blob();
    }).then(data => {
      if (controller.signal.aborted) return;
      objectUrl = URL.createObjectURL(data);
      setMedia({ data, url: objectUrl });
    }).catch(e => { if (!controller.signal.aborted) setError(errorText(e)); });
    return () => { controller.abort(); pending.current?.abort(); if (objectUrl) URL.revokeObjectURL(objectUrl); };
  }, [sample.url]);

  useEffect(() => {
    if (!dimensions) return;
    const context = overlay.current?.getContext('2d');
    const cropContext = detail.current?.getContext('2d');
    const image = input.current;
    if (!context || !cropContext || !image) return;
    const { width, height } = dimensions;
    const estimated = prediction ? scaleBoxes(prediction.boxes, width / prediction.width, height / prediction.height) : [];
    context.clearRect(0, 0, width, height);
    cropContext.clearRect(0, 0, cropContext.canvas.width, cropContext.canvas.height);
    if (showModel) drawBoxes(context, estimated, '#76efb1');

    const target = estimated[0];
    if (!target) return;
    const [x1, y1, x2, y2] = target.box;
    const side = Math.min(width, height, Math.max(144, (x2 - x1) * 3, (y2 - y1) * 3));
    if (side <= 0) return;
    const x = Math.min(width - side, Math.max(0, (x1 + x2 - side) / 2));
    const y = Math.min(height - side, Math.max(0, (y1 + y2 - side) / 2));
    const edge = cropContext.canvas.width;
    cropContext.drawImage(image, x, y, side, side, 0, 0, edge, edge);
    const inCrop = (boxes: Box[]): Box[] => scaleBoxes(boxes.filter(({ box: [a, b, c, d] }) =>
      c > x && d > y && a < x + side && b < y + side).map(({ box: [a, b, c, d], ...rest }) => ({
        ...rest, box: [a - x, b - y, c - x, d - y],
      })), edge / side, edge / side);
    if (showModel) drawBoxes(cropContext, inCrop(estimated), '#76efb1');
  }, [dimensions, prediction, showModel]);

  async function predict() {
    if (!media) return;
    const controller = new AbortController();
    pending.current = controller;
    setBusy(true); setError('');
    try {
      for (let attempt = 0; attempt < 4; attempt++) {
        const response = await fetch(API + '/visual/preview' + modelQuery(model), {
        method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: media.data, signal: controller.signal,
      });
        if (response.status === 429 && attempt < 3) {
          await new Promise(resolve => setTimeout(resolve, 700 * (attempt + 1)));
          if (controller.signal.aborted) return;
          continue;
        }
        if (!response.ok) {
          const problem = await response.json().catch(() => null);
          throw new Error(problem?.detail ?? '图片识别请求失败。');
        }
        const result: Prediction = await response.json();
        if (!controller.signal.aborted) setPrediction(result);
        break;
      }
    } catch (e) { if (!controller.signal.aborted) setError(errorText(e)); }
    finally { if (!controller.signal.aborted) setBusy(false); }
  }

  const assessed = sample.source && truth && prediction ? scoreBoxes(prediction.boxes, truth, prediction.width, prediction.height) : undefined;
  const showCrop = Boolean(prediction?.boxes.length);
  return <>
    {error && <p className="notice error" role="alert">{error}</p>}
    <div className="quality-grid">
      <section className="panel">
        <div className="panel-title"><div><h2>原始样图</h2><p>{sample.display_name}</p></div>
          <button className="primary" disabled={!dimensions || busy} onClick={() => void predict()}>{busy ? '正在识别…' : '运行线上识别'}</button></div>
        {media ? <div className="public-demo-frame" style={{ aspectRatio: dimensions ? `${dimensions.width}/${dimensions.height}` : '16/9' }}>
          <img src={media.url} ref={input} alt={sample.display_name} onLoad={e => { setDimensions({ width: e.currentTarget.naturalWidth, height: e.currentTarget.naturalHeight }); void predict(); }} />
          {dimensions && <canvas ref={overlay} className="overlay" width={dimensions.width} height={dimensions.height} aria-label="公开样图识别框" />}
        </div> : <p className="empty">等待样图加载。</p>}
        <div className="visual-toolbar">
          <label className="inline-label"><input type="checkbox" checked={showModel} onChange={e => setShowModel(e.target.checked)} />绿色实线 · 模型输出</label>
          {sample.source && <a href={sample.source} target="_blank" rel="noreferrer">{sample.credit} ↗</a>}
        </div>
      </section>
      <section className="panel">
        <div className="panel-title"><div><h2>{sample.source ? '本图检验结果' : '目标区域放大'}</h2><p>{prediction ? `${prediction.model} · ${prediction.boxes.length} 个检测框 · ${fixed(prediction.latency_ms, 1)} ms` : '等待本次模型输出'}</p></div></div>
        {sample.source && truth && <div className="challenge-outcome" role="status">
          <b>{truth.boxes.length ? `原始标注 ${truth.boxes.length} 个无人机目标` : '参考答案 · 无无人机'}</b>
          {assessed && <p>{truth.boxes.length ? `匹配 ${assessed.matched} · 未匹配标注 ${assessed.missed} · 未匹配检测框 ${assessed.extra}（IoU ≥ 0.50）` :
            assessed.extra ? `发生误报 · ${assessed.extra} 个检测框` : '无误报 · 0 个检测框'}</p>}
        </div>}
        {prediction && !showCrop && <p className="empty">本次模型未返回检测框。</p>}
        <div hidden={!showCrop}><canvas ref={detail} className="public-demo-detail" width={480} height={480} aria-label="目标区域及模型识别框" /></div>
      </section>
    </div>
  </>;
}
