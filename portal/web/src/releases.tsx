import { useEffect, useState } from 'react';
import { dateTime, errorText, fixed, newRequestId, post, request, type BenchmarkMetrics, type Model } from './api';

type Unit = 'detection' | 'quality';
type Bundle = { id: string; name: string; deployment_unit: Unit; members: Record<string, string> };
type Benchmark = { id: string; model_id: string; passed: boolean; recorded_at: string; report_sha256: string;
  gpu_name: string | null; environment_fingerprint: string; metrics: BenchmarkMetrics };
type Route = { deployment_unit: Unit; active_bundle_id: string; previous_bundle_id: string | null; revision: number; maintenance: boolean };
type Operation = { id: string; deployment_unit: Unit; action: 'publish' | 'rollback'; state: string; operator: string; reason: string; started_at: string;
  details: { failure?: string; recovery?: string; outgoing_fixed_requests_24h?: number } };
const unitNames: Record<Unit, string> = { detection: '目标检测', quality: '画质与异常' };
const phases: Record<string, string> = { queued: '排队', preflight: '预检', target_selected: '已选候选', warming_candidate: '候选预热', draining_previous: '旧实例排空', rollback_maintenance: '维护窗口', cold_start: '冷备启动', succeeded: '完成', failed: '失败', needs_attention: '等待人工处理' };

function BenchmarkHistory({ reports }: { reports: Benchmark[] }) {
  return <section className="panel">
    <div className="panel-title"><div><h2>独占 GPU 基准报告</h2><p>合批分位数按帧数折算加速比。发布门槛使用单帧 P95 和平均吞吐。</p></div></div>
    <div className="table-wrap"><table><thead><tr>
      <th>模型与环境</th><th>单帧 P95</th><th>单帧 P99</th><th>合批 P99</th><th>平均吞吐比</th><th>P95 加速比</th><th>P99 加速比</th><th>发布验收</th>
    </tr></thead><tbody>{reports.map(item => <tr key={item.id}>
      <td title={item.environment_fingerprint}><details><summary>{item.model_id}</summary><dl>
        <dt>GPU 与时间</dt><dd>{item.gpu_name ?? '—'} · {dateTime(item.recorded_at)}</dd>
        <dt>请求与批量</dt><dd>每种模式 {item.metrics.requests} 次 · 批量 {item.metrics.batchSize} 帧</dd>
        <dt>SHA-256</dt><dd><code>{item.report_sha256}</code></dd>
      </dl></details></td>
      <td>{fixed(item.metrics.p95Ms)} ms</td><td>{fixed(item.metrics.p99Ms)} ms</td><td>{fixed(item.metrics.batchP99Ms)} ms</td>
      <td>{fixed(item.metrics.batchThroughputRatio, 3)}×</td><td>{fixed(item.metrics.batchP95Speedup, 3)}×</td><td>{fixed(item.metrics.batchP99Speedup, 3)}×</td>
      <td>{item.passed ? '通过' : '未通过'}</td>
    </tr>)}</tbody></table>{!reports.length && <p className="empty">暂无独占 GPU 验收报告。</p>}</div>
  </section>;
}

export function ReleaseManager({ models, overview = false, observedVersions = [], initialUnit = 'detection' }: { models: Model[]; overview?: boolean; observedVersions?: string[]; initialUnit?: Unit }) {
  const [access, setAccess] = useState<{ release_enabled: boolean; can_publish: boolean }>();
  const [bundles, setBundles] = useState<Bundle[]>([]);
  const [reports, setReports] = useState<Benchmark[]>();
  const [routes, setRoutes] = useState<Route[]>([]);
  const [operations, setOperations] = useState<Operation[]>([]);
  const [unit, setUnit] = useState<Unit>(initialUnit);
  const [target, setTarget] = useState('');
  const [note, setNote] = useState('');
  const [name, setName] = useState('');
  const [model, setModel] = useState('');
  const [event, setEvent] = useState('');
  const [report, setReport] = useState('');
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [failure, setFailure] = useState('');

  const refresh = async () => {
    const [versions, benchmarks, deployment] = await Promise.all([
      request<Bundle[]>('/release-bundles'), overview ? Promise.resolve([] as Benchmark[]) : request<Benchmark[]>('/benchmarks'), request<{ routes: Route[]; operations: Operation[] }>('/deployments'),
    ]);
    setBundles(versions); setReports(benchmarks); setRoutes(deployment.routes); setOperations(deployment.operations);
  };

  useEffect(() => {
    request<{ release_enabled: boolean; can_publish: boolean }>('/status').then(setAccess).catch(e => setFailure(errorText(e)));
  }, []);
  useEffect(() => {
    if (!access) return;
    if (!access.release_enabled) {
      request<Benchmark[]>('/benchmarks').then(setReports).catch(e => setFailure(errorText(e)));
      return;
    }
    const fetchState = () => refresh().catch(e => setFailure(errorText(e)));
    fetchState();
    const timer = setInterval(fetchState, 5000);
    return () => clearInterval(timer);
  }, [access, overview]);

  const benchmarkHistory = reports && !overview && <details className="panel technical"><summary>查看 GPU 基准报告（{reports.length}）</summary><BenchmarkHistory reports={reports} /></details>;
  if (!access || !access.release_enabled) return <>{failure && <p className="notice error" role="alert">{failure}</p>}<p className="notice">{access ? '此环境尚未启用发布管理。' : '正在读取发布权限…'}</p>{benchmarkHistory}</>;
  const route = routes.find(item => item.deployment_unit === unit);
  const eligible = bundles.filter(item => item.deployment_unit === unit && item.id !== route?.active_bundle_id);
  const options = models.filter(item => item.source_metadata.role !== 'comparison' && item.family === unit &&
    (unit === 'detection' || item.model_id.startsWith('quality-')));
  const active = bundles.find(item => item.id === route?.active_bundle_id);
  const previous = bundles.find(item => item.id === route?.previous_bundle_id);

  async function update(action: () => Promise<unknown>, success: string) {
    setBusy(true); setFailure(''); setMessage('');
    try { await action(); await refresh(); setMessage(success); }
    catch (error) { setFailure(errorText(error)); }
    finally { setBusy(false); }
  }

  if (overview) return <section className="panel"><div className="panel-title"><div><h2>当前部署</h2><p>{access.can_publish ? '当前账号可提交发布。' : '当前账号为只读，可查看版本、切换状态和操作记录。'}</p></div></div>
    {failure && <p className="notice error" role="alert">{failure}</p>}
    <div className="version-cards">{(['detection','quality'] as const).map(key => {
      const current = routes.find(row => row.deployment_unit === key);
      const bundle = bundles.find(row => row.id === current?.active_bundle_id);
      const previous = bundles.find(row => row.id === current?.previous_bundle_id);
      return <article key={key}><h3>{unitNames[key]}</h3><strong>{!current ? '读取托管路由中' : current.maintenance ? '托管切换维护中' : bundle?.name ?? '等待登记'}</strong>
        <p>{current?.maintenance ? '维护期间请在下方「实际版本流量」核对哪些版本处理过请求。' : bundle ? Object.values(bundle.members).join(' + ') : '正在核对组合成员…'}</p>
        {key === 'detection' && <p>近 24 小时成功请求所用版本 · {observedVersions.join('、') || '暂无已归因记录'}</p>}
        {previous && <p>上一托管组合 · {previous.name}</p>}
        <a href={'#models/release/' + key}>查看{unitNames[key]}切换记录 →</a></article>;
    })}</div></section>;

  function submit(action: 'publish' | 'rollback') {
    if (!route || !note.trim()) return;
    return update(() => request(`/deployments${action === 'rollback' ? '/rollback' : ''}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': newRequestId() },
      body: JSON.stringify({ deployment_unit: unit, expected_revision: route.revision, reason: note.trim(),
        target_bundle_id: action === 'publish' ? target : null }),
    }), action === 'publish' ? '发布任务已入队。' : '回滚任务已入队。');
  }

  function seal() {
    return update(() => post('/release-bundles', { name, deployment_unit: unit,
      members: unit === 'detection' ? { detection: model } : { quality_score: model, event_detection: event },
      benchmark_id: unit === 'detection' ? report : null,
    }), '发布组合已登记。');
  }

  return <>
    {failure && <p className="notice error" role="alert">{failure}</p>}
    {message && <p className="notice" role="status">{message}</p>}
    <section className="panel setup"><div className="panel-title"><div><h2>发布与快速回滚</h2><p>查看已生效的路由修订号和上一组合。</p></div><select aria-label="部署单元" value={unit} onChange={e => { setUnit(e.target.value as Unit); setTarget(''); setModel(''); setEvent(''); setReport(''); }}><option value="detection">目标检测</option><option value="quality">画质与异常</option></select></div>
      <div className="details"><div><span>当前组合</span><b>{active?.name ?? '待初始化'}</b></div><div><span>上一组合</span><b>{previous?.name ?? '—'}</b></div><div><span>路由修订</span><b>{route?.revision ?? '—'}</b></div><div><span>状态</span><b>{route ? route.maintenance ? '维护中' : '接收请求' : '待初始化'}</b></div></div>
      {access.can_publish && route && <div className="form-grid"><label>候选组合<select value={target} onChange={e => setTarget(e.target.value)}><option value="">选择已封存组合</option>{eligible.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label><label>操作原因<input value={note} onChange={e => setNote(e.target.value)} maxLength={300} /></label>
        <button className="primary" disabled={busy || route.maintenance || !target || !note.trim()} onClick={() => submit('publish')}>提交发布</button>
        <button disabled={busy || route.maintenance || !previous || !note.trim()} onClick={() => submit('rollback')}>回滚上一组合</button>
      </div>}
    </section>
    {!access.can_publish && <p className="notice">只读账号可查看历史操作。提交发布或回滚需要发布账号。</p>}
    {access.can_publish && <section className="panel setup"><div className="panel-title"><div><h2>登记发布组合</h2><p>检测版本使用已验收的 GPU 报告，画质与异常模型成对登记。</p></div>{unit === 'detection' && <label className="button upload">导入报告与摘要<input type="file" accept=".json,application/json" onChange={e => {
      const file = e.currentTarget.files?.[0];
      if (file) update(async () => request('/benchmarks', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: await file.text() }), '基准报告已追加。');
    }} /></label>}</div>
      <div className="form-grid"><label>组合名称<input value={name} onChange={e => setName(e.target.value)} maxLength={120} /></label><label>{unit === 'detection' ? '检测版本' : '画质版本'}<select value={model} onChange={e => { setModel(e.target.value); setReport(''); }}><option value="">选择模型</option>{options.map(item => <option key={item.model_id}>{item.model_id}</option>)}</select></label>
        {unit === 'detection' ? <label>GPU 报告<select value={report} onChange={e => setReport(e.target.value)}><option value="">选择已通过报告</option>{reports?.filter(item => item.model_id === model && item.passed).map(item => <option key={item.id} value={item.id}>{item.id.slice(0,8)}</option>)}</select></label> : <label>异常模型<select value={event} onChange={e => setEvent(e.target.value)}><option value="">选择异常模型</option>{models.filter(item => item.family === 'quality' && item.model_id.startsWith('event-')).map(item => <option key={item.model_id}>{item.model_id}</option>)}</select></label>}
        <button className="primary" disabled={busy || !name.trim() || !model || (unit === 'detection' ? !report : !event)} onClick={seal}>登记组合</button>
      </div>
    </section>}
    <section className="panel"><div className="panel-title"><div><h2>发布操作记录</h2><p>显示操作者、原因和发布阶段。</p></div></div><div className="table-wrap">
      <table><thead><tr><th>时间</th><th>部署单元</th><th>操作</th><th>操作者</th><th>原因</th><th>阶段</th></tr></thead><tbody>{operations.filter(item => item.deployment_unit === unit).map(item => <tr key={item.id}>
        <td>{dateTime(item.started_at)}</td><td>{unitNames[item.deployment_unit]}</td><td>{item.action === 'publish' ? '发布' : '回滚'}</td><td>{item.operator}</td><td>{item.reason}</td><td className="operation-details">
          {phases[item.state] ?? item.state}
          {item.details.outgoing_fixed_requests_24h ? <small>过去 24 小时有 {item.details.outgoing_fixed_requests_24h.toLocaleString()} 个请求固定到原版本</small> : null}
          {item.details.failure && <small>{item.details.failure}</small>}
          {item.details.recovery && <small>{item.details.recovery}</small>}
        </td>
      </tr>)}</tbody></table>{!operations.some(item => item.deployment_unit === unit) && <p className="empty">暂无操作记录。</p>}</div>
    </section>
    {benchmarkHistory}
  </>;
}
