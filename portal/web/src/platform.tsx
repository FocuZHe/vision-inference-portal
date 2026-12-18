import { useEffect, useRef, useState } from 'react';
import { dateTime, errorText, request, requestResponse } from './api';
import { feedName, PlatformPicture, type PlatformFrame } from './platform-media';
import { InferenceLogs, ObservationLogs, Pager, ReceiverLogs, VideoLogs } from './log-browser';
import { MediaViewer, type ClipTimeline } from './media-preview';

type RecordCounts = { records: number; available: number };
type ArchiveFrame = PlatformFrame & { offset: number; has_media: number };
type ArchivePage = {
  camera: string; channels: (RecordCounts & { camera: string })[]; days: (RecordCounts & { day: string })[];
  total: number; rows: ArchiveFrame[]; page: number; page_size: number; unreadable_indexes: number;
  alerts_available: boolean; recent_alerts: number | null; truth_labels: number | null;
  selected_offset: number | null;
  coverage: { log_from: string | null; log_to: string | null; media_from: string | null; media_to: string | null };
};
type LearningLog = {
  observed_at: string; run: string; state: string; verifiedBoxes?: number; required?: number; examples?: number; truthLabels?: number;
};
const recordKey = (row: ArchiveFrame) => `${row.camera}/${row.offset}/${row.id}`;
const number = (value: number) => value.toLocaleString('zh-HK');

export function CameraArchive() {
  const [camera, setCamera] = useState('');
  const [day, setDay] = useState('');
  const [available, setAvailable] = useState(true);
  const [page, setPage] = useState(1);
  const [seek, setSeek] = useState('');
  const [draftTime, setDraftTime] = useState('');
  const [follow, setFollow] = useState(false);
  const [reload, setReload] = useState(0);
  const [data, setData] = useState<ArchivePage>();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [selected, setSelected] = useState('');
  const [playing, setPlaying] = useState(false);
  const [detect, setDetect] = useState(false);
  const [settled, setSettled] = useState('');
  const [clip, setClip] = useState<{ file: File; timeline: ClipTimeline; from: string; to: string }>();
  const [generatingClip, setGeneratingClip] = useState(false);
  const [clipError, setClipError] = useState('');
  const resume = useRef<'page-start' | 'seek' | null>(null);
  const clipRequest = useRef<AbortController>(null);
  const clipPanel = useRef<HTMLDivElement>(null);
  const filters = new URLSearchParams({ page: String(page), available: String(available) });
  if (camera) filters.set('camera', camera);
  if (day) filters.set('day', day);
  if (seek) filters.set('seek', seek);
  const archiveUrl = `/visual/platform/archive?${filters}`;

  useEffect(() => {
    const controller = new AbortController();
    const playback = resume.current;
    setLoading(true); setError('');
    if (!playback) setPlaying(false);
    request<ArchivePage>(archiveUrl, { signal: controller.signal }).then(archive => {
      if (controller.signal.aborted) return;
      const start = playback === 'page-start'
        ? [...archive.rows].reverse().find(row => row.has_media)
        : archive.rows.find(row => row.offset === archive.selected_offset);
      resume.current = null;
      setData(archive); setSelected(start ? recordKey(start) : ''); setSettled(''); setLoading(false);
      if (playback) setPlaying(Boolean(start?.has_media));
    }).catch(e => {
      if (!controller.signal.aborted) { resume.current = null; setError(errorText(e)); setLoading(false); setPlaying(false); }
    });
    return () => controller.abort();
  }, [archiveUrl, reload]);

  useEffect(() => {
    if (!follow || loading || page !== 1 || seek || day) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const latest = await request<ArchivePage>(archiveUrl, { signal: controller.signal });
        if (!controller.signal.aborted) { setData(latest); setError(''); }
      } catch (e) { if (!controller.signal.aborted) setError(errorText(e)); }
      if (!controller.signal.aborted) timer = setTimeout(poll, 5000);
    }
    timer = setTimeout(poll, 5000);
    return () => { controller.abort(); clearTimeout(timer); };
  }, [follow, loading, page, seek, day, archiveUrl]);

  const footage = (data?.rows ?? []).filter(row => row.has_media).reverse();
  const frame = follow ? data?.rows[0] : data?.rows.find(row => recordKey(row) === selected) ?? footage.at(-1) ?? data?.rows[0];
  const key = frame ? recordKey(frame) : '';
  const position = footage.findIndex(row => recordKey(row) === key);
  const following = footage[position + 1];
  const previous = footage[position - 1];
  const nextKey = following ? recordKey(following) : '';
  useEffect(() => () => clipRequest.current?.abort(), []);
  useEffect(() => { if (clip) clipPanel.current?.scrollIntoView({ block: 'start', behavior: 'smooth' }); }, [clip]);
  useEffect(() => {
    if (!playing || loading || !key || settled !== key) return;
    const timer = setTimeout(() => {
      if (nextKey) { setSelected(nextKey); setSettled(''); }
      else if (data && data.page > 1) {
        resume.current = 'page-start';
        setSettled(''); setSeek(''); setPage(data.page - 1);
      }
      else setPlaying(false);
    }, detect ? 820 : 450);
    return () => clearTimeout(timer);
  }, [playing, loading, settled, key, nextKey, detect, data]);

  const total = data?.channels.reduce((sum, item) => sum + item.records, 0);
  const retained = data?.channels.reduce((sum, item) => sum + item.available, 0);
  const maxDay = Math.max(1, ...(data?.days.map(item => item.records) ?? []));

  function resetPage(target = 1) {
    resume.current = null;
    setFollow(false); setPlaying(false); setSeek(''); setPage(target);
  }
  function goToTime(timestamp: string, play = false) {
    resume.current = play ? 'seek' : null;
    setFollow(false); setPlaying(false); setSettled('');
    if (play) setAvailable(true);
    setSeek(timestamp); setReload(n => n + 1);
  }
  function moveFrame(row: ArchiveFrame) {
    setFollow(false); setPlaying(false); setSelected(recordKey(row)); setSettled('');
  }
  function playback() {
    if (playing) { setPlaying(false); return; }
    const first = position < 0 || (position === footage.length - 1 && data?.page === 1) ? footage[0] : footage[position];
    if (first) {
      if (!available) { goToTime(first.captured_at, true); return; }
      if (recordKey(first) !== key) setSettled('');
      setFollow(false); setSelected(recordKey(first)); setPlaying(true);
    }
  }
  async function generateVideo() {
    if (footage.length < 2) return;
    const selectedFrames = footage.slice(0, 24);
    const controller = new AbortController();
    clipRequest.current = controller;
    setPlaying(false); setGeneratingClip(true); setClipError('');
    try {
      const response = await requestResponse('/visual/platform/clip', {
        method: 'POST', signal: controller.signal, headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frames: selectedFrames.map(row => row.id) }),
      });
      const blob = await response.blob();
      const fps = Number(response.headers.get('X-Source-Frame-Rate'));
      if (blob.type !== 'video/mp4' || !Number.isFinite(fps) || fps <= 0) throw new Error('生成的媒体缺少视频格式或时间轴。');
      const captured = selectedFrames.map(row => row.captured_at);
      if (!controller.signal.aborted) setClip({
        file: new File([blob], `${feedName(selectedFrames[0].camera)} · 留存帧片段.mp4`, { type: 'video/mp4' }),
        timeline: { fps, captured }, from: captured[0], to: captured.at(-1)!,
      });
    } catch (e) { if (!controller.signal.aborted) setClipError(errorText(e)); }
    finally { if (!controller.signal.aborted) setGeneratingClip(false); }
  }

  return <>
    <section className="panel archive-summary"><div><span>采集日志</span><b>{total == null ? '—' : number(total)}</b></div>
      <div><span>有原图的记录</span><b>{retained == null ? '—' : number(retained)}</b></div>
      <div><span>近期平台告警</span><b>{data?.recent_alerts ?? '—'}</b></div>
      <div><span>平台真值库</span><b>{data?.truth_labels ?? '—'}</b></div></section>
    <section className="panel">
      <div className="panel-title"><div><h2>历史采集索引</h2><p>通过通道、日期和画面留存状态筛选。时间为香港时间。</p></div><button disabled={loading} onClick={() => setReload(n => n + 1)}>刷新</button></div>
      <div className="visual-toolbar archive-filter">
        <label>光学通道<select value={data?.camera ?? ''} disabled={loading} onChange={event => { resetPage(); setCamera(event.target.value); setDay(''); }}>
          {!data?.channels.length && <option value="">等待日志</option>}{data?.channels.map(item => <option key={item.camera} value={item.camera}>{feedName(item.camera)}</option>)}
        </select></label>
        <label>采集日期<select value={day} disabled={loading} onChange={event => { resetPage(); setDay(event.target.value); }}>
          <option value="">全部日期</option>{data?.days.map(item => <option key={item.day} value={item.day}>{item.day} · {number(item.records)} 条</option>)}
        </select></label>
        <label>留存状态<select value={available ? 'media' : 'all'} disabled={loading} onChange={event => { resetPage(); setAvailable(event.target.value === 'media'); }}>
          <option value="media">有原图的记录</option><option value="all">全部日志记录</option>
        </select></label>
        <label className="inline-label"><input type="checkbox" checked={follow} onChange={event => {
          const enabled = event.target.checked;
          resetPage(); setFollow(enabled);
          if (enabled) { setDay(''); setAvailable(false); setSelected(''); }
        }} />跟随新日志</label>
      </div>
      {data?.coverage && <div className="visual-toolbar archive-coverage">
        <div><span>日志时间跨度</span><b>{dateTime(data.coverage.log_from)} 至 {dateTime(data.coverage.log_to)}</b></div>
        <div><span>留存画面跨度</span><b>{data.coverage.media_from ? `${dateTime(data.coverage.media_from)} 至 ${dateTime(data.coverage.media_to)}` : '此范围无留存原图'}</b></div>
        <form onSubmit={event => {
          event.preventDefault();
          const target = new Date(`${draftTime}+08:00`);
          if (Number.isFinite(target.getTime())) goToTime(target.toISOString());
        }}>
          <label>跳到采集时间<input type="datetime-local" step="1" required value={draftTime} onChange={event => setDraftTime(event.target.value)} /></label>
          <button disabled={loading || !draftTime}>定位</button>
        </form>
        {data.coverage.media_from && <button disabled={loading} onClick={() => goToTime(data.coverage.media_from!, true)}>从最早留存开始</button>}
      </div>}
      {data && data.days.length > 0 && <div className="archive-days" aria-label="按日采集记录">
        {data.days.map(item => <button type="button" className="archive-day" key={item.day} aria-pressed={day === item.day} disabled={loading} onClick={() => { resetPage(); setDay(day === item.day ? '' : item.day); }}>
          <span>{item.day}</span><span className="archive-volume"><i style={{ width: `${100 * item.records / maxDay}%` }}><i style={{ width: `${100 * item.available / item.records}%` }} /></i></span>
          <small>{number(item.available)} / {number(item.records)} 有图</small>
        </button>)}
      </div>}
      {!!data?.unreadable_indexes && <p className="notice error">{data.unreadable_indexes} 路索引暂不可读取。</p>}
      {error && <p className="notice error" role="alert">{error}</p>}
    </section>
    {loading ? <p className="notice" role="status">正在读取平台索引…</p> : data && <div className="archive-workspace">
      <section className="panel archive-records">
        <div className="panel-title"><div><h2>采集记录</h2><p>选择一条记录查看原图与标注。</p></div></div>
        <div className="table-wrap archive-table"><table><thead><tr><th>时间</th><th>帧序</th><th>原图</th><th>记录框</th></tr></thead>
          <tbody>{data.rows.map(row => <tr key={recordKey(row)} className={recordKey(row) === key ? 'selected' : undefined}>
            <td><button onClick={() => moveFrame(row)} aria-pressed={recordKey(row) === key}>{dateTime(row.captured_at)}</button></td>
            <td>#{row.sequence}</td><td>{row.has_media ? '可回看' : '已清理'}</td><td>{data.alerts_available ? row.platform_boxes.length : '—'}</td>
          </tr>)}</tbody></table>{!data.rows.length && <p className="empty">当前筛选没有记录。</p>}</div>
        <Pager page={data.page} pageSize={data.page_size} total={data.total} move={resetPage} />
      </section>
      <div className="archive-player">
        {frame && <section className="panel visual-toolbar archive-playback">
          <button disabled={!previous} onClick={() => previous && moveFrame(previous)}>上一帧</button>
          <button className="primary" disabled={footage.length === 0} onClick={playback}>{playing ? '暂停回看' : '连续回看'}</button>
          <button disabled={generatingClip || footage.length < 2} onClick={() => void generateVideo()}>{generatingClip ? '生成 MP4 中…' : '生成本页视频'}</button>
          <button disabled={!following || position < 0} onClick={() => following && moveFrame(following)}>下一帧</button>
          <label className="inline-label"><input type="checkbox" checked={detect} onChange={event => {
            setDetect(event.target.checked); setSettled('');
          }} />回看时逐帧识别</label>
          <span>{position >= 0 ? `${position + 1} / ${footage.length} 张留存画面` : '仅保留日志'}</span>
        </section>}
        {frame?.has_media ? <PlatformPicture key={key} frame={frame} alertsAvailable={data.alerts_available} autoDetect={playing && detect}
          onSettled={() => setSettled(key)} /> : frame && <section className="panel archive-missing">
          <h2>原图已清理</h2><p>{dateTime(frame.captured_at)} · 第 {frame.sequence} 帧 · {frame.width} × {frame.height}</p>
          <p>采集时间、帧序和来源校验值仍可核对。</p><code>{frame.id}</code>
        </section>}
      </div>
    </div>}
    {clipError && <p className="notice error" role="alert">{clipError}</p>}
    {clip && <div ref={clipPanel} className="archive-clip">
      <section className="panel">
        <div className="panel-title"><div><h2>平台留存帧视频</h2><p>{dateTime(clip.from)} 至 {dateTime(clip.to)}（香港时间） · {clip.timeline.captured.length} 张留存帧 · 每秒 {clip.timeline.fps} 张</p></div>
          <button onClick={() => setClip(undefined)}>关闭视频</button></div>
      </section>
      <MediaViewer key={clip.file.lastModified} file={clip.file} clip={clip.timeline} camera={false} />
    </div>}
  </>;
}

function LearningHistory() {
  const [page, setPage] = useState(1);
  const [data, setData] = useState<{ rows: LearningLog[]; total: number; page: number; page_size: number }>();
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    request<typeof data>(`/visual/platform/learning?page=${page}`, { signal: controller.signal })
      .then(setData).catch(e => { if (!controller.signal.aborted) setError(errorText(e)); });
    return () => controller.abort();
  }, [page]);
  return <section className="panel">
    <div className="panel-title"><div><h2>光学学习历史</h2><p>查看训练数据准备、审核框数量与运行状态。</p></div></div>
    {error && <p className="notice error" role="alert">{error}</p>}
    {!data && !error && <p className="empty">正在读取光学学习日志…</p>}
    {data && <>
      <div className="table-wrap"><table><thead><tr><th>记录时间</th><th>运行编号</th><th>状态</th><th>已核验框</th><th>所需框</th><th>样本数</th><th>真值数</th></tr></thead>
        <tbody>{data.rows.map(row => <tr key={`${row.run}/${row.observed_at}`}>
          <td>{dateTime(row.observed_at)}</td><td>{row.run}</td><td>{row.state === 'blocked_no_verified_labels' ? '等待已核验标注' : row.state === 'started' ? '启动' : row.state}</td>
          <td>{row.verifiedBoxes ?? '—'}</td><td>{row.required ?? '—'}</td><td>{row.examples ?? '—'}</td><td>{row.truthLabels ?? '—'}</td>
        </tr>)}</tbody></table></div>
      <Pager page={data.page} pageSize={data.page_size} total={data.total} move={setPage} />
    </>}
  </section>;
}

const logTabs = [
  { id: 'capture', title: '采集日志与画面', Content: CameraArchive },
  { id: 'receive', title: '光电接收日志', Content: ReceiverLogs },
  { id: 'inference', title: '逐请求推理日志', Content: InferenceLogs },
  { id: 'video', title: '视频链路日志', Content: VideoLogs },
  { id: 'observations', title: '检测与真值', Content: ObservationLogs },
  { id: 'learning', title: '光学学习日志', Content: LearningHistory },
] as const;

export function PlatformLogs({ section }: { section: string }) {
  const selected = logTabs.find(item => item.id === section) ?? logTabs[0];
  const Content = selected.Content;
  return <>
    <header className="page-head"><div><h1>平台日志</h1><p>查阅光电接收、画面采集、推理结果和视频链路状态。</p></div></header>
    <div className="log-groups" role="navigation" aria-label="日志分类">
      {[
        { title: '采集与标注', ids: ['capture','observations','learning'] },
        { title: '服务与链路', ids: ['inference','receive','video'] },
      ].map(group => <section key={group.title}><h2>{group.title}</h2><div className="section-tabs">
        {group.ids.map(id => { const item = logTabs.find(t => t.id === id)!; return <a key={id} href={'#platform/' + id} aria-current={id === selected.id ? 'page' : undefined}>{item.title}</a>; })}
      </div></section>)}
    </div>
    <Content />
  </>;
}
