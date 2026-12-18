import { SectionNav } from './section-nav';
import { useEffect, useRef, useState } from 'react';
import { init, use } from 'echarts/core';
import { LineChart } from 'echarts/charts';
import { GridComponent, LegendComponent, TooltipComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import { API, dateTime, errorText, fixed, request } from './api';
import { PlatformOverview } from './platform-media';

use([LineChart, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer]);

interface Counters {
  requests: number;
  successful_requests: number;
  success_frames: number | null;
  errors: number;
  known_end_to_end: number;
  end_to_end_ms: number[] | null;
  service_latency_ms: number[] | null;
  fps: number | null;
}

export type Traffic = { routing_mode: string; requested_version: string | null; served_version: string | null; requests: number; successful_requests: number; success_frames: number | null };
type Series = Counters & { bucket: string };
type Report = {
  summary: Counters; series: Series[]; start: string; end: string; traffic: Traffic[];
  freshness: { observed_at: string | null; ingested_at: string | null };
  collectors: { source: string; accepted: number | string; rejected: number | string }[];
  predictions: { scored_frames: number | null; frames_with_boxes: number | null; box_count: number | null; confidence_buckets: (number | null)[] };
};
type Resource = { observed_at: string; gpu_used_mib: number | null; memory_bytes: number | null; health: string | null; restart_count: number };
type LabelReadiness = { observed_at: string; state: string; verified_boxes: number; truth_labels: number };
type ServiceSnapshot = {
  available: boolean; observed_at: string | null; requests_observed?: number; mean_latency_ms?: number | null;
  process_rss_bytes?: number | null; visible_gpu_bytes?: number | null;
};

const labels: Record<string, string> = { active: '托管 active', pinned: '固定版本', legacy_body: '旧 Body 合同', legacy_direct: '原有直连', unknown: '未知' };

type TrendField = 'end_to_end_ms' | 'service_latency_ms' | 'fps';

function Trend({ points, field }: { points: Series[]; field: TrendField }) {
  const node = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!node.current) return;
    const chart = init(node.current);
    const resize = new ResizeObserver(() => chart.resize());
    resize.observe(node.current);
    chart.setOption({
      color: ['#278970', '#2549a4', '#b86528'],
      textStyle: { fontFamily: 'Microsoft YaHei, sans-serif', color: '#486056' },
      tooltip: { trigger: 'axis', valueFormatter: (v: unknown) => typeof v === 'number' ? `${v.toFixed(2)} ${field === 'fps' ? '帧/s' : 'ms'}` : '—' },
      legend: { top: 2 }, grid: { top: 45, right: 16, bottom: 34, left: 63 },
      xAxis: { type: 'category', data: points.map(point => dateTime(point.bucket).split(' ').at(-1)?.slice(0, 5)), axisLabel: { hideOverlap: true } },
      yAxis: { type: 'value', name: field === 'fps' ? '帧/s' : '毫秒', min: 0, splitLine: { lineStyle: { color: '#e3ebe7' } } },
      series: field === 'fps' ? [{ name: '成功帧吞吐', type: 'line', symbolSize: 4, data: points.map(point => point.fps) }] : ['P50', 'P95', 'P99'].map((name, index) => ({
        name, type: 'line', symbolSize: 4, data: points.map(point => point[field]?.[index] ?? null),
      })),
    });
    return () => { resize.disconnect(); chart.dispose(); };
  }, [field, points]);
  return <div ref={node} className="chart" aria-label={field === 'fps' ? '成功帧吞吐趋势' : '推理延迟分位数趋势'} />;
}

function Predictions({ data }: { data: Report['predictions'] }) {
  const highest = Math.max(1,...data.confidence_buckets.map(value => value ?? 0));
  const zeroRate = data.scored_frames && data.frames_with_boxes != null ? ((data.scored_frames-data.frames_with_boxes)/data.scored_frames)*100 : null;
  const perFrame = data.scored_frames && data.box_count != null ? data.box_count / data.scored_frames : null;
  const available = data.confidence_buckets.some(value => value != null);
  return <section className="panel"><div className="panel-title"><div><h2>检测结果分布</h2><p>{data.scored_frames ?? '—'} 个已统计帧 · 空检率 {fixed(zeroRate,1)}% · 每帧 {fixed(perFrame)} 个框</p></div></div>
    {available ? <div className="confidence-bars" aria-label="置信度分桶，单位为框">
      {data.confidence_buckets.map((value,i) => <div key={i} title={`${i*10}%–${(i+1)*10}% · ${value ?? '未知'} 个框`}>
        <label>{i*10}–{(i+1)*10}%</label><span><i style={{ width: `${100*(value??0)/highest}%` }} /></span><b>{value ?? '—'}</b>
      </div>)}
    </div> : <p className="empty">所选日志没有置信度明细。</p>}
  </section>;
}

export function TrafficTable({ traffic }: { traffic: Traffic[] }) {
  const attempts = traffic.reduce((n, row) => n + row.requests, 0);
  const known = traffic.reduce((n, row) => n + (row.served_version ? row.successful_requests : 0), 0);
  const total = traffic.reduce((n, row) => n + row.successful_requests, 0);
  const knownFrames = traffic.every(row => !row.successful_requests || row.success_frames != null);
  const frames = traffic.reduce((n, row) => n + (row.success_frames ?? 0), 0);
  return <section className="panel">
    <div className="panel-title"><div><h2>实际版本流量</h2><p>按实际服务版本和请求路由统计。已归因 {total ? `${(100 * known / total).toFixed(1)}%` : '—'}</p></div></div>
    <div className="table-wrap"><table><thead><tr><th>路由</th><th>请求版本</th><th>实际版本</th><th>请求</th><th>全部请求占比</th><th>成功请求占比</th><th>成功帧占比</th></tr></thead>
      <tbody>{traffic.map((row, i) => <tr key={i}><td>{labels[row.routing_mode] ?? row.routing_mode}</td><td>{row.requested_version ?? '未知'}</td><td>{row.served_version ?? '未知'}</td><td>{row.requests.toLocaleString()}</td><td>{attempts ? `${(100 * row.requests / attempts).toFixed(1)}%` : '—'}</td><td>{total ? `${(100 * row.successful_requests / total).toFixed(1)}%` : '—'}</td><td>{knownFrames && frames ? `${(100 * (row.success_frames ?? 0) / frames).toFixed(1)}%` : '—'}</td></tr>)}</tbody>
    </table>{traffic.length === 0 && <p className="empty">所选时间窗没有请求记录。</p>}</div>
  </section>;
}

export function Monitor({ section }: { section: string }) {
  const diagnostics = section === 'health';
  const [selectedWorkload, setWorkload] = useState<'acceptance' | 'production'>();
  const [minutes, setMinutes] = useState(480);
  const [kind, setKind] = useState('');
  const [date, setDate] = useState('');
  const [selectedLatency, setLatency] = useState<TrendField>();
  const [report, setReport] = useState<Report>();
  const [resources, setResources] = useState<Resource[]>();
  const [connection, setConnection] = useState('连接中');
  const [error, setError] = useState('');
  const [liveEnabled, setLiveEnabled] = useState<boolean>();
  const workload = selectedWorkload ?? (liveEnabled ? 'production' : 'acceptance');
  const latency = selectedLatency ?? (workload === 'production' ? 'service_latency_ms' : 'end_to_end_ms');
  const [labelReadiness, setLabelReadiness] = useState<LabelReadiness>();
  const [serviceSnapshot, setServiceSnapshot] = useState<ServiceSnapshot>();
  useEffect(() => { request<{ live_enabled: boolean }>('/status').then(status => setLiveEnabled(status.live_enabled)).catch(e => setError(errorText(e))); }, []);
  useEffect(() => {
    if (workload !== 'production') return;
    let stopped = false;
    const refresh = () => {
      request<LabelReadiness | null>('/metrics/label-readiness').then(result => {
        if (!stopped) setLabelReadiness(result ?? undefined);
      }).catch(() => { if (!stopped) setLabelReadiness(undefined); });
      request<ServiceSnapshot | null>('/metrics/service-snapshot').then(result => {
        if (!stopped) setServiceSnapshot(result ?? undefined);
      }).catch(() => { if (!stopped) setServiceSnapshot(undefined); });
    };
    refresh();
    const timer = setInterval(refresh, 30_000);
    return () => { stopped = true; clearInterval(timer); };
  }, [workload]);
  useEffect(() => {
    let stopped = false;
    let generation = 0;
    setReport(undefined);
    setError('');
    const parameters = new URLSearchParams({ workload, minutes: String(minutes), step: minutes <= 60 ? '60' : '1800' });
    if (kind) parameters.set('input_kind', kind);
    if (date) parameters.set('end', new Date(date).toISOString());
    const refresh = () => {
      const current = ++generation;
      request<Report>(`/metrics/series?${parameters}`).then(data => {
        if (!stopped && current === generation) { setReport(data); setError(''); }
      }).catch(e => { if (!stopped) setError(errorText(e)); });
    };
    refresh();
    setConnection('连接中');
    const stream = new EventSource(`${API}/events/stream`);
    let interval: ReturnType<typeof setInterval> | undefined;
    stream.addEventListener('snapshot', () => { setConnection('实时更新'); refresh(); });
    stream.onerror = () => {
      stream.close();
      setConnection('5 秒轮询');
      interval = setInterval(refresh, 5000);
    };
    if (workload === 'acceptance') request<Resource[]>('/metrics/resources').then(data => { if (!stopped) setResources(data); }).catch(() => {});
    return () => { stopped = true; stream.close(); if (interval) clearInterval(interval); };
  }, [workload, minutes, date, kind]);

  const summary = report?.summary;
  const sideLatency = workload === 'production' && latency !== 'end_to_end_ms';
  const newest = workload === 'acceptance' ? resources?.at(-1) : undefined;
  return <>
    <header className="page-head"><div><p className="eyebrow">运行观测</p><h1>监控总览</h1><p>查看推理流量、处理延迟和实际模型版本。</p></div><span className="pill"><i />{connection}</span></header>
    <SectionNav page="monitor" current={diagnostics ? 'health' : 'metrics'} choices={[['metrics','流量与延迟'],['health','采集与资源']]} />
    <div className="filter-bar">
      <label>数据来源<select value={workload} onChange={e => { setWorkload(e.target.value as typeof workload); setLatency(undefined); setDate(''); }}><option value="acceptance">历史验收</option><option value="production">线上推理</option></select></label>
      <label>时间窗口<select value={minutes} onChange={e => setMinutes(Number(e.target.value))}><option value={60}>1 小时</option><option value={480}>8 小时</option><option value={1440}>24 小时</option></select></label>
      <label>请求类型<select value={kind} onChange={e => setKind(e.target.value)}><option value="">全部</option><option value="frame">单帧</option><option value="batch">合批</option><option value="video">视频</option></select></label>
      <label>截至时间<input aria-label="截至时间（浏览器本地时区）" type="datetime-local" value={date} onChange={e => setDate(e.target.value)} /></label>
      <span className="filter-end">最近记录&nbsp; {dateTime(report?.freshness.observed_at)}</span>
    </div>
    {error && <p className="notice error" role="alert">{error}</p>}
    {workload === 'production' && liveEnabled === false && <p className="notice">线上推理事件源待接入，当前可切换至历史验收查看已核验数据。</p>}
    {!diagnostics && <>
    <div className="kpis">
      <article><span>请求数</span><strong>{summary?.requests.toLocaleString() ?? '—'}</strong><small>{summary?.successful_requests.toLocaleString() ?? '—'} 次成功 · {summary?.errors ?? '—'} 次失败</small></article>
      <article><span>成功帧吞吐</span><strong>{fixed(summary?.fps)} <em>帧/s</em></strong><small>按所选时间窗折算</small></article>
      <article><span>P95 {sideLatency ? '服务侧延迟' : '端到端延迟'}</span><strong>{fixed((sideLatency ? summary?.service_latency_ms : summary?.end_to_end_ms)?.[1], 1)} <em>ms</em></strong><small>按成功请求时延计算</small></article>
      <article><span>P99 {sideLatency ? '服务侧延迟' : '端到端延迟'}</span><strong>{fixed((sideLatency ? summary?.service_latency_ms : summary?.end_to_end_ms)?.[2], 1)} <em>ms</em></strong><small>{summary && summary.successful_requests < 1000 ? '样本少于 1,000 次' : '按请求分位数'}</small></article>
    </div>
    <section className="panel"><div className="panel-title"><div><h2>{latency === 'fps' ? '成功帧吞吐趋势' : '推理延迟趋势'}</h2><p>浏览器显示香港时间。每条曲线使用各时间桶内的实际请求计算。</p></div><select aria-label="趋势口径" value={latency} onChange={e => setLatency(e.target.value as TrendField)}><option value="end_to_end_ms">端到端</option><option value="service_latency_ms">服务侧</option><option value="fps">成功帧吞吐</option></select></div>
      {report?.series.length ? <Trend points={report.series} field={latency} /> : <p className="empty">{report ? '所选时间窗没有延迟记录。' : '正在取数…'}</p>}
    </section>
    <TrafficTable traffic={report?.traffic ?? []} />
    {report?.predictions && <Predictions data={report.predictions} />}
    </>}
    {diagnostics && <><PlatformOverview />
    {workload === 'production' && serviceSnapshot && <section className="panel">
      <div className="panel-title"><div><h2>现有推理服务遥测</h2><p>服务启动后累计值 · 采样时间 {dateTime(serviceSnapshot.observed_at)}</p></div></div>
      {serviceSnapshot.available ? <div className="details">
        <div><span>推理观测数</span><b>{serviceSnapshot.requests_observed?.toLocaleString() ?? '—'}</b></div>
        <div><span>平均服务耗时</span><b>{serviceSnapshot.mean_latency_ms == null ? '—' : `${fixed(serviceSnapshot.mean_latency_ms)} ms`}</b></div>
        <div><span>进程内存</span><b>{serviceSnapshot.process_rss_bytes == null ? '—' : `${fixed(serviceSnapshot.process_rss_bytes / 2 ** 20)} MiB`}</b></div>
        <div><span>可见 GPU 总显存占用</span><b>{serviceSnapshot.visible_gpu_bytes == null ? '—' : `${fixed(serviceSnapshot.visible_gpu_bytes / 2 ** 20)} MiB`}</b></div>
      </div> : <p className="empty">暂时无法读取推理服务遥测。</p>}
    </section>}
    {workload === 'production' && labelReadiness && <section className="panel">
      <div className="panel-title"><div><h2>平台真值就绪情况</h2><p>来自光学学习日志的最近一条就绪记录。</p></div></div>
      <div className="details">
        <div><span>记录时间</span><b>{dateTime(labelReadiness.observed_at)}</b></div>
        <div><span>已核验标注框</span><b>{labelReadiness.verified_boxes.toLocaleString()}</b></div>
        <div><span>真值标签</span><b>{labelReadiness.truth_labels.toLocaleString()}</b></div>
        <div><span>评测准备状态</span><b>{labelReadiness.state === 'blocked_no_verified_labels' ? '等待已核验标注' : labelReadiness.state}</b></div>
      </div>
    </section>}
    <section className="panel"><div className="panel-title"><div><h2>采集与资源</h2><p>采集拒绝、资源观测和真实标签就绪情况。</p></div></div>
      <div className="details">
        <div><span>最后入库</span><b>{dateTime(report?.freshness.ingested_at)}</b></div>
        <div><span>采集拒绝行</span><b>{report?.collectors.reduce((acc, item) => acc + Number(item.rejected), 0) ?? '—'}</b></div>
        <div><span>最近显存观测{newest ? ' · 验收' : ''}</span><b>{newest?.gpu_used_mib == null ? '—' : `${newest.gpu_used_mib} MiB`}</b></div>
        <div><span>精度口径</span><b>按已导入的 COCO 评测集</b></div>
      </div>
    </section><div className="related-links"><a href="#platform/inference">查看逐请求日志 →</a><a href="#platform/learning">查看光学学习历史 →</a></div></>}
  </>;
}
