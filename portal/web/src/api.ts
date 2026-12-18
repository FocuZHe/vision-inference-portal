export const API = '/api/v1';

export function newRequestId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), value => value.toString(16).padStart(2, '0')).join('');
}

export async function requestResponse(path: string, options?: RequestInit): Promise<Response> {
  const response = await fetch(`${API}${path}`, { credentials: 'same-origin', ...options });
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    const details = payload?.detail;
    const message = typeof details === 'string' ? details : Array.isArray(details)
      ? details.map(item => item.msg).join('；') : `请求失败（${response.status}）`;
    throw new Error(message);
  }
  return response;
}

export async function request<T>(path: string, options?: RequestInit): Promise<T> {
  return (await requestResponse(path, options)).json();
}

export const post = <T>(path: string, payload: unknown) => request<T>(path, {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
});

export interface Model {
  model_id: string;
  family: string;
  artifact_ref: string | null;
  batch_ref: string | null;
  artifact_sha256: string | null;
  weight_ref: string;
  weight_sha256: string;
  registered_at: string;
  notes: string;
  source_metadata: { role?: string; profile?: string; trainingSource?: string; trainingMetrics?: Record<string, string | number>; uploadedAt?: string };
}

export interface Sample {
  id: string;
  source: 'upload' | 'historical' | 'fixture' | 'sampled';
  kind: 'image' | 'video';
  display_name: string;
  content_sha256: string;
  byte_size: number;
  retention_class: string;
}

export interface BenchmarkMetrics {
  p95Ms: number; p99Ms: number; batchP95Ms: number; batchP99Ms: number;
  singleThroughput: number; batch8Throughput: number; requests: number; batchSize: number;
  batchThroughputRatio: number | null; batchP95Speedup: number | null; batchP99Speedup: number | null;
}

export interface Job<T> {
  id: string;
  status: 'queued' | 'running' | 'failed' | 'succeeded';
  result: T | null;
  error: string | null;
  payload: Record<string, string>;
  created_at: string;
}

export const dateTime = (value?: string | null) => value ? new Intl.DateTimeFormat('zh-HK', {
  timeZone: 'Asia/Hong_Kong', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit',
  hourCycle: 'h23',
}).format(new Date(value)) : '—';

export const errorText = (error: unknown) => error instanceof Error ? error.message : '请求失败';
export const fixed = (value: number | null | undefined, places = 2) => value == null ? '—' : value.toFixed(places);
