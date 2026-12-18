import { StrictMode, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { dateTime, errorText, request, type Model } from './api';
import { Compare } from './compare';
import { Evaluate } from './evaluate';
import { Monitor, TrafficTable, type Traffic } from './monitor';
import { ReleaseManager } from './releases';
import { PublicDemo } from './public-demo';
import { Visual } from './visual';
import { PlatformLogs } from './platform';
import { QualityPreview } from './quality';
import { SectionNav } from './section-nav';
import { PreviewProvider, PreviewModelPicker, usePreviewModel } from './preview-model';
import { PlatformTargets } from './platform-targets';
import './style.css';

const navigation = [
  { id: 'visual-public', label: '图片识别演示', icon: '▣' },
  { id: 'quality', label: '视频分拣', icon: '◈' },
  { id: 'compare', label: '新旧模型对比', icon: '◫' },
  { id: 'visual', label: '实时识别', icon: '◎' },
  { id: 'platform', label: '平台日志', icon: '▦' },
  { id: 'monitor', label: '监控总览', icon: '▤' },
  { id: 'models', label: '模型版本', icon: '◇' },
  { id: 'evaluate', label: '离线评测', icon: '≡' },
] as const;
const navGroups = [
  { title: '效果展示', items: navigation.slice(0, 3) },
  { title: '平台运行', items: navigation.slice(3, 6) },
  { title: '模型管理', items: navigation.slice(6) },
];
type Page = typeof navigation[number]['id'];
const currentPage = (hash: string): Page =>
  navigation.find(item => `#${item.id}` === hash.split('/')[0])?.id ?? 'visual';

function Versions({ models, section }: { models: Model[]; section: string }) {
  const view = section.split('/')[0] === 'release' ? 'release' : 'registry';
  const [family, setFamily] = useState('');
  const preview = usePreviewModel();
  const [traffic, setTraffic] = useState<Traffic[]>([]);
  const [error, setError] = useState('');
  useEffect(() => {
    let stopped = false;
    const refresh = () => request<{traffic: Traffic[]}>('/metrics/series?workload=production&minutes=1440').then(result => {
      if (!stopped) setTraffic(result.traffic);
    }).catch(e => { if (!stopped) setError(errorText(e)); });
    refresh();
    const timer = setInterval(refresh, 5000);
    return () => { stopped = true; clearInterval(timer); };
  }, []);
  const families: Record<string, string> = { detection: '目标检测', quality: '画质与异常' };
  const roles: Record<string, string> = { active: '登记为活动', rollback: '登记为回滚', shadow: '影子' };
  return <>
    <header className="page-head"><div><p className="eyebrow">制品与版本</p><h1>模型版本</h1><p>先查看各服务的部署状态，再选择版本查看制品或切换记录。</p></div></header>
    {error && <p className="notice error" role="alert">{error}</p>}
    <SectionNav page="models" current={view} choices={[['registry','版本总览'],['release','发布与回滚']]} />
    {view === 'registry' && <><section className="panel"><div className="panel-title"><div><h2>切换展示模型</h2><p>选择在图片、历史画面和实时识别中使用的模型。</p></div><a className="button" href="#visual-public">打开效果展示 →</a></div><PreviewModelPicker /></section><ReleaseManager models={models} overview observedVersions={[...new Set(traffic.filter(row => row.successful_requests > 0 && models.some(model => model.family === 'detection' && model.model_id === row.served_version)).map(row => row.served_version!))]} /><section className="panel"><div className="panel-title"><div><h2>版本清单</h2><p>查看本机登记制品及其训练来源。</p></div><label>模型类别 <select value={family} onChange={e => setFamily(e.target.value)}><option value="">全部</option>{Object.entries(families).map(([key,text]) => <option key={key} value={key}>{text}</option>)}</select></label></div>
      <div className="table-wrap"><table><thead><tr><th>版本</th><th>模型族</th><th>登记角色</th><th>登记时间</th><th>版本详情</th></tr></thead>
        <tbody>{models.filter(row => !family || row.family === family).map(model => <tr key={model.model_id}><td><b>{model.model_id}</b></td><td>{families[model.family] ?? model.family}</td><td>{roles[model.source_metadata.role ?? ''] ?? '—'}</td>
          <td>{dateTime(model.registered_at)}</td>
          <td><details><summary>查看详情</summary><dl>
            <dt>FP32 制品</dt><dd>{model.artifact_ref ?? '未登记'}<br/><code>{model.artifact_sha256}</code></dd>
            <dt>批量制品</dt><dd>{model.batch_ref ?? '未登记'}</dd>
            <dt>权重路径</dt><dd title={model.weight_sha256}>{model.weight_ref}</dd>
            <dt>上传时间</dt><dd>{model.source_metadata.uploadedAt ? dateTime(model.source_metadata.uploadedAt) : '—'}</dd>
            <dt>训练来源</dt><dd>{model.source_metadata.trainingSource || '—'}</dd>
            <dt>训练指标</dt><dd>{Object.entries(model.source_metadata.trainingMetrics ?? {}).map(([name, value]) => `${name} ${value}`).join(' · ') || '—'}</dd>
            <dt>备注</dt><dd>{model.notes || '—'}</dd>
            {preview.choices.includes(model.model_id) && <dd><button onClick={() => { preview.choose(model.model_id); location.hash = 'visual-public'; }}>用此版本查看效果</button></dd>}
          </dl></details></td></tr>)}</tbody>
      </table>{!models.length && <p className="empty">暂无登记版本。</p>}</div>
    </section>
    <TrafficTable traffic={traffic} /></>}
    {view === 'release' && <ReleaseManager key={section} models={models} initialUnit={section.endsWith('/quality') ? 'quality' : 'detection'} />}
  </>;
}

function Portal() {
  const [hash, setHash] = useState(() => location.hash);
  const page = currentPage(hash);
  const section = hash.split('/').slice(1).join('/');
  const [models, setModels] = useState<Model[]>([]);
  const [error, setError] = useState('');
  useEffect(() => {
    const switchPage = () => { setHash(location.hash); window.scrollTo(0, 0); };
    window.addEventListener('hashchange', switchPage);
    const controller = new AbortController();
    let loading = false;
    const refresh = async () => {
      if (loading) return;
      loading = true;
      try {
        const rows = await request<Model[]>('/models', { signal: controller.signal });
        if (!controller.signal.aborted) { setModels(rows); setError(''); }
      } catch (e) { if (!controller.signal.aborted) setError(errorText(e)); }
      finally { loading = false; }
    };
    void refresh();
    const timer = setInterval(refresh, 30000);
    window.addEventListener('focus', refresh);
    return () => { controller.abort(); clearInterval(timer); window.removeEventListener('focus', refresh); window.removeEventListener('hashchange', switchPage); };
  }, []);
  return <div className="layout">
    <aside className="sidebar">
      <a href="#visual-public" className="brand"><span className="brand-mark" aria-hidden="true"><i/><i/><i/><i/></span><div><strong>模型运行台</strong><small>Vision Inference</small></div></a>
      <nav aria-label="网站导航">{navGroups.map(({ title, items }) =>
        <div className="nav-group" key={title}><small>{title}</small>{items.map(item =>
          <a key={item.id} href={'#' + item.id} aria-current={item.id === page ? 'page' : undefined}>
            <span aria-hidden="true">{item.icon}</span>{item.label}
          </a>)}</div>)}</nav>
      <p className="sidebar-foot">内网工作台 <span>·</span> 香港时间</p>
    </aside>
    <main>{error && <p className="notice error" role="alert">模型目录 · {error}</p>}
      {page === 'visual-public' && <>
        <header className="page-head"><div><h1>图片识别演示</h1><p>点击图片即可查看当前模型的检测框。</p></div><a className="button" href="#compare">新旧模型对比 →</a></header>
        <PreviewModelPicker />
        <div className="section-tabs" role="navigation" aria-label="展示来源">
          <a href="#visual-public" aria-current={section !== 'platform' ? 'page' : undefined}>样片展示</a>
          <a href="#visual-public/platform" aria-current={section === 'platform' ? 'page' : undefined}>平台无人机记录</a>
        </div>
        {section === 'platform' ? <PlatformTargets /> : <PublicDemo />}
      </>}
      {page === 'platform' && <PlatformLogs section={section} />}
      {page === 'monitor' && <Monitor section={section} />}
      {page === 'visual' && <Visual key={hash} />}
      {page === 'quality' && <QualityPreview />}
      {page === 'compare' && <Compare models={models} />}
      {page === 'models' && <Versions models={models} section={section} />}
      {page === 'evaluate' && <Evaluate models={models} section={section} />}
    </main>
  </div>;
}

createRoot(document.getElementById('root')!).render(<StrictMode><PreviewProvider><Portal /></PreviewProvider></StrictMode>);
