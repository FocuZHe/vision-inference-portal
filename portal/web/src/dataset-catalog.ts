import { useEffect, useState } from 'react';
import { errorText, request } from './api';

export type Dataset = { id: string; name: string; images: number; created_at: string; content_sha256: string };
export type Member = { id: string; display_name: string; image_id: number };

export function useDatasetCatalog() {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [error, setError] = useState('');
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    let loading = false;
    async function refresh() {
      if (loading) return;
      loading = true;
      try {
        const rows = await request<Dataset[]>('/datasets', { signal: controller.signal });
        if (!controller.signal.aborted) { setDatasets(rows); setError(''); }
      } catch (e) { if (!controller.signal.aborted) setError(errorText(e)); }
      finally { loading = false; }
    }
    void refresh();
    const timer = setInterval(refresh, 30000);
    window.addEventListener('focus', refresh);
    return () => { controller.abort(); clearInterval(timer); window.removeEventListener('focus', refresh); };
  }, [revision]);
  return { datasets, error, refreshCatalog: () => setRevision(value => value + 1) };
}
