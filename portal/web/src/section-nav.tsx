type Choice = readonly [string, string];

export function SectionNav({ page, current, choices }: { page: string; current: string; choices: readonly Choice[] }) {
  return <div className="section-tabs" role="navigation" aria-label="页面分区">{choices.map(([id, label]) =>
    <a key={id} href={'#' + page + '/' + id} aria-current={current === id ? 'page' : undefined}>{label}</a>)}</div>;
}
