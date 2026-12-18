import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';
import { errorText, request } from './api';

type Catalog = { default: string; versions: string[] };
const PreviewModel = createContext({
  model: '', choices: [] as string[], error: '', choose: (_model: string) => {},
});
const storageKey = 'task4-preview-model';

export function PreviewProvider({ children }: { children: ReactNode }) {
  const [catalog, setCatalog] = useState<Catalog>();
  const [error, setError] = useState('');
  const [preference, setPreference] = useState(() => localStorage.getItem(storageKey) ?? '');
  useEffect(() => {
    const controller = new AbortController();
    const refresh = () => request<Catalog>('/visual/models', { signal: controller.signal }).then(data => {
      if (!controller.signal.aborted) { setCatalog(data); setError(''); }
    }).catch(e => { if (!controller.signal.aborted) setError(errorText(e)); });
    void refresh();
    const timer = setInterval(refresh, 30000);
    return () => { controller.abort(); clearInterval(timer); };
  }, []);
  const choices = catalog?.versions ?? [];
  const model = choices.includes(preference) ? preference : catalog?.default ?? '';
  function choose(value: string) {
    if (!choices.includes(value)) return;
    setPreference(value);
    localStorage.setItem(storageKey, value);
  }
  return <PreviewModel.Provider value={{ model, choices, error, choose }}>{children}</PreviewModel.Provider>;
}

export function usePreviewModel() { return useContext(PreviewModel); }
export function modelQuery(model: string) { return model ? '?' + new URLSearchParams({ model_version: model }) : ''; }

export function PreviewModelPicker() {
  const { model, choices, choose, error } = usePreviewModel();
  return <div className="preview-model-picker">
    <label>本浏览器展示模型 <select value={model} onChange={event => choose(event.target.value)} disabled={!choices.length}>
      {!choices.length && <option value="">默认版本</option>}
      {choices.map(version => <option key={version}>{version}</option>)}
    </select></label>
    {error && <small role="status">版本目录暂不可用</small>}
  </div>;
}
