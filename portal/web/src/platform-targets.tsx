import { useEffect, useState } from 'react';
import { API, dateTime, errorText, request } from './api';
import { feedName, frameKey, PlatformPicture, type PlatformFrame } from './platform-media';

type Feed = { rows: PlatformFrame[]; checked_at: string; truth_available: boolean; alerts_available: boolean };

export function PlatformTargets() {
  const [feed, setFeed] = useState<Feed>();
  const [selected, setSelected] = useState('');
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      try {
        const result = await request<Feed>('/visual/platform/targets', { signal: controller.signal });
        if (!controller.signal.aborted) { setFeed(result); setError(''); }
      } catch (e) { if (!controller.signal.aborted) setError(errorText(e)); }
      if (!controller.signal.aborted) timer = setTimeout(refresh, 5000);
    }
    void refresh();
    return () => { controller.abort(); clearTimeout(timer); };
  }, []);
  const frame = feed?.rows.find(row => frameKey(row) === selected) ?? feed?.rows[0];
  return <>
    <section className="panel">
      <div className="panel-title"><div><h2>平台无人机记录</h2><p>每 5 秒检查平台新记录。匹配到留存原图后，可用当前展示模型复检。</p></div>
        <a href="#visual">查看实时通道 →</a></div>
      {feed && <div className="visual-toolbar">
        <label className="inline-label"><input type="checkbox" checked={!selected}
          onChange={e => setSelected(e.target.checked ? '' : frame ? frameKey(frame) : '')} disabled={!frame} />跟随最新一条</label>
        <span>最近检查 {dateTime(feed.checked_at)} · {feed.rows.length} 条有留存画面的记录</span>
      </div>}
      {error && <p className="notice error" role="alert">{error}</p>}
      {feed && (!feed.alerts_available || !feed.truth_available) && <p className="notice">部分平台数据源暂不可读，下次检查会重试。</p>}
      {feed && !frame && <p className="empty">近期没有能与留存画面关联的无人机告警或已核验标注。<a href="#platform/capture">查看平台原始采集记录 →</a></p>}
      {!!feed?.rows.length && <div className="filmstrip" aria-label="选择平台无人机画面">{feed.rows.map(row =>
        <button key={frameKey(row)} aria-pressed={frameKey(row) === (frame && frameKey(frame))} onClick={() => setSelected(frameKey(row))}>
          <img src={API + '/visual/platform/' + row.id + '/media'} alt="" loading="lazy" />
          <span>{row.ground_truth.length ? '已核验标注' : '平台告警'}<small>{feedName(row.camera)} · {dateTime(row.captured_at)}</small></span>
        </button>)}</div>}
    </section>
    {frame && <PlatformPicture key={frameKey(frame)} frame={frame} alertsAvailable={Boolean(feed?.alerts_available)} autoDetect={true} />}
  </>;
}
