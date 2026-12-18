import { RandomDraw, registerDraw, type Draw } from './random-draw';
import { useDatasetCatalog, type Dataset } from './dataset-catalog';
import { SectionNav } from './section-nav';
import { useEffect, useRef, useState } from 'react';
import { init, use } from 'echarts/core';
import { LineChart } from 'echarts/charts';
import { GridComponent, LegendComponent, TooltipComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import { API, dateTime, errorText, post, request, type Job, type Model, type Sample } from './api';
import type { GroundTruth } from './annotations';

use([LineChart, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer]);

type COCODocument = { images: { id: number; file_name?: string }[]; annotations: unknown[]; categories: unknown[] };
type Score = { tp?: number; fp?: number; fn?: number; annotation_count?: number; map_50_95: number | null; ap50: number | null; precision: number | null; recall: number | null; image_count: number; dataset_name: string };
const percent = (value: number | undefined | null) => value == null ? '—' : `${(value * 100).toFixed(1)}%`;
const states: Record<string, string> = { queued: '排队', running: '运行中', succeeded: '完成', failed: '失败' };

function DatasetFrames({ dataset }: { dataset: string }) {
  const [members, setMembers] = useState<{ id: string; display_name: string; image_id: number }[]>([]);
  const [selected, setSelected] = useState('');
  const [groundTruth, setGroundTruth] = useState<GroundTruth>();
  const [error, setError] = useState('');
  const image = members.find(member => String(member.image_id) === selected) ?? members[0];

  useEffect(() => {
    const controller = new AbortController();
    request<typeof members>(`/datasets/${dataset}/samples`, { signal: controller.signal })
      .then(setMembers).catch(e => { if (!controller.signal.aborted) setError(errorText(e)); });
    return () => controller.abort();
  }, [dataset]);

  useEffect(() => {
    if (!image) return;
    const controller = new AbortController();
    setGroundTruth(undefined); setError('');
    request<GroundTruth[]>(`/samples/${image.id}/ground-truth`, { signal: controller.signal })
      .then(rows => setGroundTruth(rows.find(row => row.dataset_id === dataset && row.image_id === image.image_id)))
      .catch(e => { if (!controller.signal.aborted) setError(errorText(e)); });
    return () => controller.abort();
  }, [dataset, image]);

  return <section className="panel">
    <div className="panel-title"><div><h2>数据集标注预览</h2><p>查看原图及参考标注数量。</p></div></div>
    <div className="visual-toolbar">
      <label>标注图像<select value={image?.image_id ?? ''} onChange={event => setSelected(event.target.value)}>
        {members.map(row => <option value={row.image_id} key={row.image_id}>{row.display_name} · #{row.image_id}</option>)}
      </select></label>
      {groundTruth && <span>{groundTruth.boxes.length} 个真值框</span>}
    </div>
    {error && <p className="notice error" role="alert">{error}</p>}
    {image && groundTruth && <div className="picture-stage visual-stage" style={{ aspectRatio: `${groundTruth.width}/${groundTruth.height}` }}>
      <img alt={image.display_name} src={`${API}/samples/${image.id}/media`} onError={() => setError('该样本已过期或原图不可用。')}
        onLoad={event => {
          if (event.currentTarget.naturalWidth !== groundTruth.width || event.currentTarget.naturalHeight !== groundTruth.height) {
            setError('标注尺寸与原图不匹配。');
          }
        }} />
    </div>}
  </section>;
}

function ScoreHistory({ jobs, dataset }: { jobs: Job<Score>[]; dataset: string }) {
  const node = useRef<HTMLDivElement>(null);
  const points = jobs.filter(job => job.status === 'succeeded' && job.payload.dataset_id === dataset).reverse();
  useEffect(() => {
    if (!node.current || !points.length) return;
    const chart = init(node.current);
    const resize = new ResizeObserver(() => chart.resize());
    resize.observe(node.current);
    const metrics = { map_50_95: 'mAP50–95', ap50: 'AP50', precision: 'Precision', recall: 'Recall' } as const;
    chart.setOption({
      color: ['#278970', '#2549a4', '#b86528', '#7e5ba5'],
      legend: { top: 2 },
      tooltip: { trigger: 'axis', valueFormatter: (value: unknown) => typeof value === 'number' ? percent(value) : '—' },
      grid: { top: 45, right: 16, bottom: 40, left: 55 },
      xAxis: { type: 'category', data: points.map(job => `${dateTime(job.created_at)} · ${job.payload.model_id}`), axisLabel: { hideOverlap: true } },
      yAxis: { type: 'value', min: 0, max: 1, axisLabel: { formatter: (value: number) => percent(value) } },
      series: (Object.keys(metrics) as (keyof typeof metrics)[]).map(metric => ({
        name: metrics[metric], type: 'line', symbolSize: 7, data: points.map(job => job.result?.[metric] ?? null),
      })),
    });
    return () => { resize.disconnect(); chart.dispose(); };
  }, [jobs, dataset]);
  return points.length ? <div ref={node} className="chart" aria-label="同一数据集的模型精度趋势" /> :
    <p className="empty">{dataset ? '该数据集暂无已完成评测。' : '选择数据集查看可直接比较的历史精度。'}</p>;
}

export function Evaluate({ models, section }: { models: Model[]; section: string }) {
  const view = section === 'run' || section === 'data' ? section : 'results';
  const { datasets, error: catalogError, refreshCatalog } = useDatasetCatalog();
  const [samples, setSamples] = useState<Sample[]>([]);
  const [jobs, setJobs] = useState<Job<Score>[]>([]);
  const [coco, setCoco] = useState<COCODocument>();
  const [name, setName] = useState('');
  const [mapping, setMapping] = useState<Record<number, string>>({});
  const [selectedDataset, setDataset] = useState('');
  const dataset = selectedDataset || datasets[0]?.id || '';
  const [reportDataset, setReportDataset] = useState('');
  const reportJobs = reportDataset ? jobs.filter(job => job.payload.dataset_id === reportDataset) : jobs;
  const latest = reportJobs.find(job => job.status === 'succeeded' && job.result);
  const comparison = latest && reportJobs.find(job => job.status === 'succeeded' && job.result && job.payload.dataset_id === latest.payload.dataset_id && job.payload.model_id !== latest.payload.model_id);
  const [model, setModel] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const loadJobs = () => request<Job<Score>[]>('/evaluations').then(setJobs).catch(e => setError(errorText(e)));

  useEffect(() => {
    const controller = new AbortController();
    const refreshSamples = () => request<Sample[]>('/samples?limit=500', { signal: controller.signal }).then(rows => { if (!controller.signal.aborted) setSamples(rows.filter(row => row.kind === 'image')); }).catch(e => { if (!controller.signal.aborted) setError(errorText(e)); });
    void refreshSamples();
    window.addEventListener('focus', refreshSamples);
    loadJobs();
    const interval = setInterval(loadJobs, 5000);
    return () => { clearInterval(interval); window.removeEventListener('focus', refreshSamples); controller.abort(); };
  }, []);

  async function read(file?: File) {
    if (!file) return;
    setError(''); setNotice(''); setCoco(undefined);
    try {
      if (file.size > 5 * 1024 ** 2) throw new Error('COCO JSON 须小于 5 MiB。');
      const document: COCODocument = JSON.parse(await file.text());
      if (!Array.isArray(document.images) || document.images.length === 0 || document.images.length > 500 || !Array.isArray(document.annotations) || !Array.isArray(document.categories)) throw new Error('COCO JSON 须包含 1 至 500 张 images，以及 annotations 和 categories。');
      if (new Set(document.images.map(item => item.id)).size !== document.images.length) throw new Error('COCO 图像 ID 有重复。');
      const match: Record<number, string> = {};
      for (const image of document.images) {
        const basename = image.file_name?.split(/[/\\]/).at(-1);
        const candidates = samples.filter(sample => sample.display_name === basename);
        if (candidates.length === 1) match[image.id] = candidates[0].id;
      }
      setName(file.name.replace(/\.json$/i, '').slice(0, 120));
      setMapping(match); setCoco(document);
    } catch (error) { setError(errorText(error)); }
  }

  async function attach() {
    setBusy(true); setError('');
    try {
      const saved = await post<Dataset>('/datasets', { name, coco, sample_ids: mapping });
      refreshCatalog();
      setDataset(saved.id); setCoco(undefined); setNotice('COCO 数据集已登记。');
    } catch (error) { setError(errorText(error)); }
    finally { setBusy(false); }
  }
  async function evaluateDraw(draw: Draw) {
    const pair = ['yolo11n-dut-old', 'yolo11n-dut-new'];
    if (!pair.every(id => models.some(row => row.model_id === id && row.artifact_ref))) throw new Error('新旧模型制品尚未全部登记。');
    const subset = await registerDraw(draw);
    refreshCatalog(); setDataset(subset.id);
    for (const id of pair) {
      await request('/evaluations', { method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': 'draw-' + subset.id + '-' + id },
        body: JSON.stringify({ dataset_id: subset.id, model_id: id }) });
    }
    setReportDataset(subset.id); setNotice('同批新旧模型评测已提交 · 种子 ' + draw.seed);
    await loadJobs(); location.hash = 'evaluate/results';
  }
  async function run() {
    setBusy(true); setError('');
    try {
      await post('/evaluations', { dataset_id: dataset, model_id: model });
      setNotice('离线评测已入队。'); setReportDataset(dataset);
      await loadJobs();
      location.hash = 'evaluate/results';
    } catch (error) { setError(errorText(error)); }
    finally { setBusy(false); }
  }

  return <>
    <header className="page-head"><div><p className="eyebrow">真值评测</p><h1>离线评测</h1><p>把模型画出的框和人工标好的框逐一核对，统计找对了多少、漏掉多少、又误报了多少。</p></div></header>
    {(catalogError || error) && <p className="notice error" role="alert">{catalogError || error}</p>}
    {notice && <p className="notice" role="status">{notice}</p>}
    <SectionNav page="evaluate" current={view} choices={[['results','评测结果'],['run','运行新评测'],['data','数据集与标注']]} />
    {view === 'data' && <>
      <section className="panel"><div className="panel-title"><div><h2>已登记数据集</h2><p>点击数据集查看原图与标注。登记时间为香港时间。</p></div></div>
        <div className="section-tabs">{datasets.map(row => <button key={row.id} aria-pressed={row.id === dataset} onClick={() => setDataset(row.id)}>{row.name} · {dateTime(row.created_at)}</button>)}</div>
      </section>
      <label className="dataset-picker">预览数据集 <select value={dataset} onChange={e => setDataset(e.target.value)}>{datasets.map(row => <option key={row.id} value={row.id}>{row.name} · {row.images} 张</option>)}</select></label>
    {dataset && <DatasetFrames key={dataset} dataset={dataset} />}
    <section className="panel setup"><div className="panel-title"><div><h2>数据集</h2><p>支持 CVAT 和 Label Studio 的 COCO 导出。本期检测版本支持单类 drone 或 uav。</p></div><label className="button upload">选择 COCO JSON<input type="file" accept=".json,application/json" onChange={e => read(e.currentTarget.files?.[0])} /></label></div>
      {coco && <div className="coco-editor">
        <label>数据集名称<input value={name} maxLength={120} onChange={e => setName(e.target.value)} /></label>
        <div className="mappings">{coco.images.map(image => <label key={image.id}>{image.file_name ?? `图像 ${image.id}`}<select value={mapping[image.id] ?? ''} onChange={e => setMapping({ ...mapping, [image.id]: e.target.value })}>
          <option value="">选择样本</option>{samples.map(row => <option key={row.id} value={row.id}>{row.display_name}</option>)}
        </select></label>)}</div>
        <button className="primary" disabled={!name.trim() || busy || coco.images.some(item => !mapping[item.id])} onClick={attach}>登记数据集</button>
      </div>}
    </section>
    </>}
    {view === 'run' && <>
    {import.meta.env.VITE_RANDOM_POOLS === "1" && <RandomDraw onEvaluate={evaluateDraw} />}
    <section className="panel setup"><div className="panel-title"><div><h2>整组数据集评测</h2><p>基于固定的模型制品和数据集版本。Precision / Recall 使用 IoU 0.50、置信度 0.25。</p></div></div>
      <div className="form-grid evaluation-form">
        <label>评测数据集<select value={dataset} onChange={e => setDataset(e.target.value)}><option value="">选择数据集</option>{datasets.map(row => <option key={row.id} value={row.id}>{row.name} · {row.images} 张</option>)}</select></label>
        <label>模型版本<select value={model} onChange={e => setModel(e.target.value)}><option value="">选择模型</option>{models.filter(row => row.family === 'detection' && row.artifact_ref).map(row => <option key={row.model_id}>{row.model_id}</option>)}</select></label>
        <button className="primary" onClick={run} disabled={busy || !dataset || !model}>提交评测</button>
      </div>
    </section>
    </>}
    {view === 'results' && <>
      <label className="dataset-picker">筛选评测结果 <select value={reportDataset} onChange={e => setReportDataset(e.target.value)}><option value="">全部数据集</option>{datasets.map(row => <option key={row.id} value={row.id}>{row.name}</option>)}</select></label>
    <section className="panel"><div className="panel-title"><div><h2>模型在这组图片上表现如何？</h2>
      <p>{latest?.result ? latest.result.dataset_name + ' · ' + latest.result.image_count + ' 张图片 · 同组图片上的版本结果' : '完成一次带标注的图片评测后，即可查看结果。'}</p></div></div>
      {latest && <div className="version-cards">{[latest, comparison].map(job => job?.result && <article key={job.id}><h3>{job.payload.model_id}</h3>
        <dl className="score-counts"><div><dt>正确检出</dt><dd>{job.result.tp ?? '—'}</dd></div><div><dt>漏检</dt><dd>{job.result.fn ?? '—'}</dd></div><div><dt>误报</dt><dd>{job.result.fp ?? '—'}</dd></div></dl>
        <p>精确率 {percent(job.result.precision)} · 召回率 {percent(job.result.recall)}</p></article>)}</div>}
      <div className="related-links eval-help"><a href="#evaluate/run">随机抽检新旧模型 →</a><a href="#evaluate/data" onClick={() => setDataset(latest?.payload.dataset_id || dataset)}>看人工标注的原图 →</a><a href="#evaluate/run" onClick={() => setDataset(latest?.payload.dataset_id || dataset)}>用模型再测一次 →</a></div>
    </section>
    <section className="panel"><div className="panel-title"><div><h2>评测记录</h2><p>精度按真值数据集计算，结果附样本数。</p></div></div>

      {reportDataset && <ScoreHistory jobs={reportJobs} dataset={reportDataset} />}
      <div className="table-wrap"><table><thead><tr><th>时间</th><th>模型</th><th>数据集</th><th>mAP50–95</th><th>AP50</th><th>精确率</th><th>召回率</th><th>状态</th></tr></thead>
        <tbody>{reportJobs.map(job => <tr key={job.id}><td>{dateTime(job.created_at)}</td><td>{job.payload.model_id}</td><td>{job.result ? `${job.result.dataset_name} · ${job.result.image_count} 张` : '—'}</td>
          <td>{percent(job.result?.map_50_95)}</td><td>{percent(job.result?.ap50)}</td><td>{percent(job.result?.precision)}</td><td>{percent(job.result?.recall)}</td><td title={job.error ?? undefined}>{states[job.status]}{job.error ? ` · ${job.error}` : ''}</td></tr>)}</tbody>
      </table>{!reportJobs.length && <p className="empty">当前筛选下暂无离线评测记录。</p>}</div>
    </section></>}
  </>;
}
