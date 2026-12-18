import { useEffect, useState } from 'react';
import { dateTime, fixed, errorText, request } from './api';

const count = (value: number) => value.toLocaleString('zh-HK');
const names: Record<string, string> = {
  '00010001': '设备状态', '00040001': '协议回执', '03010001': '光电遥测',
  '03050001': '视频描述', '03050002': '光电检测',
};
const channels: Record<string, string> = { visible: '可见光', infrared: '红外' };
type Page<T> = { rows: T[]; total: number; page: number; page_size: number };
type DatedPage<T> = Page<T> & { days: string[] };

export function Pager({ page, pageSize, total, move }: { page: number; pageSize: number; total: number; move: (page: number) => void }) {
  const pages = Math.max(1, Math.ceil(total / pageSize));
  return <div className="archive-pager">
    <span>{count(total)} 条 · 第 {page} / {count(pages)} 页</span>
    <button aria-label="上一页" disabled={page <= 1} onClick={() => move(page - 1)}>上一页</button>
    <button aria-label="下一页" disabled={page >= pages} onClick={() => move(page + 1)}>下一页</button>
    {pages > 2 && <form onSubmit={event => {
      event.preventDefault();
      const target = Number(new FormData(event.currentTarget).get('page'));
      if (Number.isInteger(target) && target >= 1 && target <= pages) move(target);
    }}><input name="page" aria-label="跳转页码" type="number" min="1" max={pages} required /><button>跳转</button></form>}
  </div>;
}

function useEntries<T>(url: string, follow: boolean) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      try {
        const result = await request<T>(url, { signal: controller.signal });
        if (!controller.signal.aborted) { setData(result); setError(''); setLoading(false); }
      } catch (e) {
        if (!controller.signal.aborted) { setError(errorText(e)); setLoading(false); }
      }
      if (follow && !controller.signal.aborted) timer = setTimeout(refresh, 5000);
    }
    setLoading(true); setError('');
    void refresh();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [url, follow]);
  return { data, error, loading };
}

function DaySelect({ days, day, change }: { days?: string[]; day: string; change: (day: string) => void }) {
  return <label>香港日期<select value={day} onChange={event => change(event.target.value)}>
    <option value="">全部日期</option>{days?.map(value => <option key={value}>{value}</option>)}
  </select></label>;
}

function LiveControl({ follow, change }: { follow: boolean; change: (enabled: boolean) => void }) {
  return <label className="inline-label"><input type="checkbox" checked={follow} onChange={event => change(event.target.checked)} />跟随最新记录</label>;
}

function LoadNotice({ loading, error }: { loading: boolean; error: string }) {
  return <>{error ? <p className="notice error" role="alert">{error}</p> : loading && <p className="notice" role="status">正在读取日志…</p>}</>;
}

type ReceiveRow = { at: string; file: string; offset: number; code: string; sequence: string; session: string; bytes: number };
type ReceiverPage = DatedPage<ReceiveRow> & { all_records: number; from: string | null; to: string | null; codes: string[]; unreadable_files: number };

export function ReceiverLogs() {
  const [day, setDay] = useState('');
  const [code, setCode] = useState('');
  const [page, setPage] = useState(1);
  const [follow, setFollow] = useState(true);
  const filters = new URLSearchParams({ page: String(page) });
  if (day) filters.set('day', day);
  if (code) filters.set('code', code);
  const { data, error, loading } = useEntries<ReceiverPage>(`/visual/platform/receive-log?${filters}`, follow && !day && page === 1);
  return <section className="panel">
    <div className="panel-title"><div><h2>光电接收日志</h2><p>{data ? `${count(data.all_records)} 条 · ${dateTime(data.from)} 至 ${dateTime(data.to)}（香港时间）` : '按时间和消息类型查阅平台收到的光电记录。'}</p></div></div>
    <div className="visual-toolbar">
      <DaySelect days={data?.days} day={day} change={value => { setDay(value); setPage(1); }} />
      <label>消息类型<select value={code} onChange={event => { setCode(event.target.value); setPage(1); }}>
        <option value="">全部类型</option>{data?.codes.map(value => <option key={value} value={value}>{names[value] ?? value}</option>)}
      </select></label>
      <LiveControl follow={follow} change={enabled => { setFollow(enabled); if (enabled) { setDay(''); setPage(1); } }} />
    </div>
    <LoadNotice loading={loading} error={error} />
    {!!data?.unreadable_files && <p className="notice error">{data.unreadable_files} 份平台索引暂不可读。</p>}
    {data && !loading && !error && <>
      <div className="table-wrap"><table><thead><tr><th>接收时间</th><th>消息类型</th><th>编号</th><th>序号</th><th>会话</th><th>长度</th></tr></thead><tbody>
        {data.rows.map(row => <tr key={`${row.file}/${row.offset}`}><td>{dateTime(row.at)}</td><td>{names[row.code] ?? '其他光电消息'}</td>
          <td><code>{row.code}</code></td><td>{row.sequence}</td><td>{row.session}</td><td>{count(row.bytes)} B</td></tr>)}
      </tbody></table>{!data.rows.length && <p className="empty">当前筛选没有接收记录。</p>}</div>
      <Pager page={data.page} pageSize={data.page_size} total={data.total} move={setPage} />
    </>}
  </section>;
}

type InferenceRow = { event_id: string; event_time: string; source: string; request_id: string; requested_version: string | null;
  served_version: string | null; input_kind: string; frame_count: number | null; http_status: number | null; error_code: string | null; service_latency_ms: number | null };

export function InferenceLogs() {
  const [stream, setStream] = useState('production');
  const [day, setDay] = useState('');
  const [page, setPage] = useState(1);
  const [follow, setFollow] = useState(true);
  const filters = new URLSearchParams({ stream, page: String(page) });
  if (day) filters.set('day', day);
  const { data, error, loading } = useEntries<DatedPage<InferenceRow>>(`/visual/platform/inference-log?${filters}`, follow && !day && page === 1 && stream !== 'acceptance');
  return <section className="panel">
    <div className="panel-title"><div><h2>逐请求推理日志</h2><p>按请求查实际模型版本、处理帧数、耗时和错误码。</p></div><a href="#monitor">打开监控总览</a></div>
    <div className="visual-toolbar">
      <label>请求来源<select value={stream} onChange={event => { setStream(event.target.value); setDay(''); setPage(1); }}>
        <option value="production">线上推理</option><option value="preview">网页识别预览</option>
        <option value="validation">上线核验</option><option value="acceptance">历史验收</option>
      </select></label>
      <DaySelect days={data?.days} day={day} change={value => { setDay(value); setPage(1); }} />
      <LiveControl follow={follow} change={enabled => { setFollow(enabled); if (enabled) { setDay(''); setPage(1); } }} />
    </div>
    <LoadNotice loading={loading} error={error} />
    {data && !loading && !error && <>
      <div className="table-wrap"><table><thead><tr><th>时间</th><th>来源</th><th>请求 ID</th><th>模型</th><th>类型</th><th>帧数</th><th>结果</th><th>服务耗时</th></tr></thead><tbody>
        {data.rows.map(row => <tr key={row.event_id}><td>{dateTime(row.event_time)}</td><td>{row.source}</td><td className="log-id">{row.request_id}</td>
          <td>{row.served_version ?? (row.requested_version ? `${row.requested_version}（请求）` : '—')}</td>
          <td>{({frame:'单帧',batch:'批量',video:'视频'} as Record<string,string>)[row.input_kind] ?? '—'}</td>
          <td>{row.frame_count ?? '—'}</td><td>{row.error_code ?? row.http_status ?? '—'}</td>
          <td>{row.service_latency_ms == null ? '—' : `${fixed(row.service_latency_ms, 1)} ms`}</td></tr>)}
      </tbody></table>{!data.rows.length && <p className="empty">当前来源没有推理记录。</p>}</div>
      <Pager page={data.page} pageSize={data.page_size} total={data.total} move={setPage} />
    </>}
  </section>;
}

type JournalRow = { at: string; source: string; channel: string | null; kind: string };

export function VideoLogs() {
  const [day, setDay] = useState('');
  const [page, setPage] = useState(1);
  const [follow, setFollow] = useState(true);
  const filters = new URLSearchParams({ page: String(page) });
  if (day) filters.set('day', day);
  const { data, error, loading } = useEntries<Page<JournalRow> & { limited: boolean }>(`/visual/platform/video-log?${filters}`, follow && !day && page === 1);
  return <section className="panel">
    <div className="panel-title"><div><h2>视频链路日志</h2><p>查看视频转发无输入和采集超时。默认最近七天。</p></div><a href="#visual">打开实时识别</a></div>
    <div className="visual-toolbar">
      <label>香港日期<input type="date" value={day} onChange={event => { setDay(event.target.value); setPage(1); }} /></label>
      <LiveControl follow={follow} change={enabled => { setFollow(enabled); if (enabled) { setDay(''); setPage(1); } }} />
    </div>
    <LoadNotice loading={loading} error={error} />
    {data && !loading && !error && <>
      {data.limited && <p className="notice">已显示最近 10,000 条。选择日期可查看指定日期的日志。</p>}
      <div className="table-wrap"><table><thead><tr><th>时间</th><th>来源</th><th>通道</th><th>事件</th></tr></thead><tbody>
        {data.rows.map((row, i) => <tr key={`${row.at}/${i}`}><td>{dateTime(row.at)}</td><td>{row.source === 'mediamtx.service' ? '视频转发' : '光学采集'}</td>
          <td>{row.channel ? channels[row.channel] : '—'}</td><td>{row.kind === 'no_input' ? '视频源无输入' : '拉流超时'}</td></tr>)}
      </tbody></table>{!data.rows.length && <p className="empty">此时间范围没有视频链路故障记录。</p>}</div>
      <Pager page={data.page} pageSize={data.page_size} total={data.total} move={setPage} />
    </>}
  </section>;
}

type Observation = { id?: string; at: string | null; label: string | null; status: string | null; confidence: number | null; verified: boolean | null; boxes: number };
export function ObservationLogs() {
  const [kind, setKind] = useState<'alerts' | 'truth'>('alerts');
  const [page, setPage] = useState(1);
  const { data, error, loading } = useEntries<Page<Observation> & { limited: boolean }>(
    `/visual/platform/observations?kind=${kind}&page=${page}`, page === 1,
  );
  return <section className="panel">
    <div className="panel-title"><div><h2>平台检测与真值</h2><p>查看平台告警和人工标注记录。</p></div></div>
    <div className="visual-toolbar">
      <label>记录类型<select value={kind} onChange={event => { setKind(event.target.value as typeof kind); setPage(1); }}>
        <option value="alerts">平台检测告警</option><option value="truth">人工真值</option>
      </select></label>
    </div>
    <LoadNotice loading={loading} error={error} />
    {data && !loading && !error && <>
      {data.limited && <p className="notice">平台接口返回最近 500 条记录。</p>}
      <div className="table-wrap"><table><thead><tr><th>时间</th><th>类别</th><th>状态</th><th>置信度</th><th>标注框</th></tr></thead><tbody>
        {data.rows.map((row, i) => <tr key={row.id ?? i}><td>{dateTime(row.at)}</td><td>{row.label ?? '—'}</td>
          <td>{kind === 'truth' ? row.verified ? '已核验' : '待核验' : row.status ?? '—'}</td>
          <td>{row.confidence == null ? '—' : `${fixed(row.confidence * 100, 1)}%`}</td><td>{row.boxes}</td></tr>)}
      </tbody></table>{!data.rows.length && <p className="empty">{kind === 'alerts' ? '平台告警流当前没有记录。' : '平台真值库当前没有记录。'}</p>}</div>
      <Pager page={data.page} pageSize={data.page_size} total={data.total} move={setPage} />
    </>}
  </section>;
}
