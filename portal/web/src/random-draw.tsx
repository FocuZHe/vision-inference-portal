import { sha256 } from 'js-sha256';
import { useEffect, useState } from 'react';
import { API, errorText, post, request } from './api';
import type { Member } from './dataset-catalog';

type Entry = { image_id: number; source_id: string | number; sha256: string; width: number; height: number; boxes: [number, number, number, number][] };
type Pool = { source: string; split: string; dataset_id: string; digest: string; name: string; rows: Entry[] };
export type Draw = { source: string; seed: string; pool: Pool; rows: (Entry & Member)[] };
export const pools = ['DUT', 'DroneDetectionDataset'];

async function json<T>(url: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error('读取抽样库失败，请重试。');
  return response.json();
}

export function loadPool(source: string, signal?: AbortSignal) {
  return json<Pool>('/random-pools/' + source + '.json', signal);
}

export async function poolMembers(pool: Pool, signal?: AbortSignal) {
  const members = await request<Member[]>('/datasets/' + pool.dataset_id + '/samples', { signal });
  const byId = new Map(members.map(row => [row.image_id, row]));
  if (members.length !== pool.rows.length) throw new Error('数据库成员和抽样清单不一致。');
  return pool.rows.map(row => {
    const member = byId.get(row.image_id);
    if (!member) throw new Error('原图尚未登记。');
    return { ...row, ...member };
  });
}

async function drawRows(source: string, pool: Pool, count: number, seed: string): Promise<Draw> {
  const rows = await poolMembers(pool);
  if (count > rows.length) throw new Error('抽样张数超过现有图片。');
  const ranked = rows.map(entry => {
    const rank = sha256([pool.digest, seed, entry.sha256].join('/'));
    return { rank, entry };
  });
  ranked.sort((a,b) => a.rank < b.rank ? -1 : a.rank > b.rank ? 1 : a.entry.image_id - b.entry.image_id);
  return { source, seed, pool, rows: ranked.slice(0, count).map(row => row.entry) };
}

export async function registerDraw(draw: Draw) {
  const images = draw.rows.map(({ image_id: id, display_name: file_name, width, height }) => ({ id, file_name, width, height }));
  const annotations = draw.rows.flatMap(row => row.boxes.map(bbox => ({ image_id: row.image_id, category_id: 1, bbox })))
    .map((row,index) => ({ ...row, id: index+1 }));
  return post<{id: string}>('/datasets', {
    name: draw.source + ' 随机抽检 · ' + images.length + ' 张 · 种子 ' + draw.seed + ' · 库 ' + draw.pool.digest.slice(0, 12),
    coco: { images, annotations, categories: [{ id: 1, name: 'drone' }] },
    sample_ids: Object.fromEntries(draw.rows.map(row => [row.image_id, row.id])),
  });
}

export function RandomDraw({ onEvaluate }: { onEvaluate: (draw: Draw) => Promise<void> }) {
  const [source, setSource] = useState(pools[0]);
  const [pool, setPool] = useState<Pool>();
  const [size, setSize] = useState(20);
  const [seed, setSeed] = useState('');
  const [selection, setSelection] = useState<Draw>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    loadPool(source, controller.signal).then(data => {
      if (!controller.signal.aborted) setPool(data);
    }).catch(e => { if (!controller.signal.aborted) setError(errorText(e)); });
    return () => controller.abort();
  }, [source]);
  async function pick() {
    if (!pool) return;
    setBusy(true); setError('');
    try {
      const effectiveSeed = seed.trim() || String(crypto.getRandomValues(new Uint32Array(1))[0]);
      const batch = await drawRows(source, pool, size, effectiveSeed);
      setSelection(batch);
    } catch (e) { setError(errorText(e)); }
    finally { setBusy(false); }
  }
  async function evaluate() {
    if (!selection) return;
    setBusy(true); setError('');
    try { await onEvaluate(selection); }
    catch (e) { setError(errorText(e)); }
    finally { setBusy(false); }
  }
  return <section className="panel random-draw"><div className="panel-title"><div><h2>随机抽检</h2><p>每批图片不重复。同一抽样库、张数和种子会抽到同一批图。</p></div>
    {pool && <a href={'https://huggingface.co/datasets/' + pool.source} target="_blank" rel="noreferrer">来源 ↗</a>}</div>
    <fieldset disabled={busy} className="visual-toolbar"><label>抽样库 <select value={source} onChange={e => {
      if (e.target.value === source) return;
      setPool(undefined); setSelection(undefined); setError(''); setSource(e.target.value);
    }}>{pools.map(key => <option key={key}>{key}</option>)}</select></label>
      <span>{pool ? pool.rows.length + ' 张可抽 · 库 ' + pool.digest.slice(0, 12) : error ? '抽样库暂不可用' : '正在读取…'}</span>
      <label>抽取张数 <select value={size} onChange={e => { setSize(Number(e.target.value)); setSelection(undefined); }}>{[10,15,20].map(n => <option key={n}>{n}</option>)}</select></label>
      <label>种子 <input aria-label="随机种子" value={seed} maxLength={20} placeholder="自动生成" onChange={e => { setSeed(e.target.value.replace(/[^a-zA-Z0-9_-]/g,'')); setSelection(undefined); }} /></label>
      <button className="primary" disabled={!pool} onClick={pick}>抽取一批</button>
    </fieldset>
    {selection && <div className="visual-toolbar"><span>本批 {selection.rows.length} 张 · 种子 <b>{selection.seed}</b></span>
      <button className="primary" disabled={busy} onClick={evaluate}>用同一批评测新旧模型</button>
      <details><summary>抽样清单</summary>{selection.rows.map(row => <a className="draw-member" key={row.id} href={API+'/samples/'+row.id+'/media'} target="_blank" rel="noreferrer">{row.display_name}</a>)}</details></div>}
    {error && <p className="notice error" role="alert">{error}</p>}
  </section>;
}
