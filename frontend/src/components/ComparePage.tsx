import { useEffect, useMemo, useRef, useState } from 'react';
import type { HealthInfo, Settings } from '../types';
import type { ExecutionTrace } from '../trace/types';
import { askApi } from '../api/client';
import { activeVersusWall, formatMs, formatTokens } from '../trace/derive';

interface CompareResult {
  variant: string;
  status: 'pending' | 'running' | 'done' | 'error' | 'aborted';
  answer?: string;
  citations?: string[];
  evidence?: string[];
  trace?: ExecutionTrace;
  error?: string;
}

interface ComparePageProps {
  health: HealthInfo | null;
  settings: Settings;
  onInspect: (trace: ExecutionTrace) => void;
}

export function ComparePage({ health, settings, onInspect }: ComparePageProps) {
  const variants = health?.selectable_variants ?? (health ? [health.variant] : ['B4']);
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState<string[]>([]);
  const [results, setResults] = useState<CompareResult[]>([]);
  const [running, setRunning] = useState(false);
  const controller = useRef<AbortController | null>(null);

  useEffect(() => {
    setSelected((prev) => {
      const valid = prev.filter((item) => variants.includes(item));
      const desired = Math.min(2, variants.length);
      if (valid.length >= desired) return valid;
      const preferred = ['B3', 'B4'].filter((item) => variants.includes(item));
      return preferred.length > 0 ? preferred : variants.slice(0, 2);
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [health?.variant, variants.join(',')]);

  const evidenceOverlap = useMemo(() => {
    const map: Record<string, number> = {};
    const done = results.filter((item) => item.trace);
    done.forEach((left, index) => {
      done.forEach((right, other) => {
        if (other <= index) return;
        const a = new Set(left.evidence ?? []);
        const b = new Set(right.evidence ?? []);
        map[`${left.variant}-${right.variant}`] = [...a].filter((id) => b.has(id)).length;
      });
    });
    return map;
  }, [results]);

  const toggle = (variant: string) => {
    setSelected((prev) =>
      prev.includes(variant) ? prev.filter((item) => item !== variant) : [...prev, variant],
    );
  };

  const run = async () => {
    const text = query.trim();
    if (!text || running || selected.length === 0) return;
    const abort = new AbortController();
    controller.current = abort;
    setRunning(true);
    setResults(selected.map((variant) => ({ variant, status: 'pending' })));
    for (const variant of selected) {
      if (abort.signal.aborted) {
        setResults((prev) => prev.map((item) => item.variant === variant && item.status === 'pending' ? { ...item, status: 'aborted' } : item));
        continue;
      }
      setResults((prev) => prev.map((item) => item.variant === variant ? { ...item, status: 'running' } : item));
      try {
        const answer = await askApi(text, { ...settings, variant: variant as Settings['variant'] }, {
          includeTrace: true,
          signal: abort.signal,
        });
        const trace = answer.trace ?? undefined;
        setResults((prev) => prev.map((item) => item.variant === variant ? {
          ...item,
          status: 'done',
          answer: answer.text,
          citations: answer.citations.map((citation) => citation.chunkId),
          evidence: (trace?.attempts.at(-1)?.final_evidence ?? []).map((candidate) => candidate.chunk_id),
          trace,
        } : item));
      } catch (error) {
        const aborted = abort.signal.aborted;
        setResults((prev) => prev.map((item) => item.variant === variant ? {
          ...item,
          status: aborted ? 'aborted' : 'error',
          error: aborted ? 'dihentikan oleh pengguna' : error instanceof Error ? error.message : String(error),
        } : item));
        if (aborted) break;
      }
    }
    setRunning(false);
    controller.current = null;
  };

  const stop = () => {
    controller.current?.abort();
  };

  return (
    <div className="win compare-page">
      <div className="win-title">
        <span>COMPARE</span>
        <span>{running ? 'berjalan berurutan' : `${selected.length} varian dipilih`}</span>
      </div>
      <div className="compare-controls">
        <textarea
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          rows={2}
          placeholder="Pertanyaan yang sama untuk semua varian"
          aria-label="Pertanyaan perbandingan"
        />
        <div className="compare-variants">
          {variants.map((variant) => (
            <label key={variant} className="compare-check">
              <input
                type="checkbox"
                checked={selected.includes(variant)}
                onChange={() => toggle(variant)}
                disabled={running}
              />
              {variant}
              {variant === 'B5' && <span className="pill">pilot SFT v1</span>}
            </label>
          ))}
        </div>
        <div className="answer-actions">
          <button className="btn primary" onClick={run} disabled={running || !query.trim() || selected.length === 0}>
            Jalankan
          </button>
          <button className="btn" onClick={stop} disabled={!running}>Stop</button>
          <span className="sub">Berurutan, bukan paralel. Stop hanya menghentikan penantian klien.</span>
        </div>
      </div>
      <div className="compare-note">
        Perbandingan varian ladder bersifat bundled, bukan ablasi kausal. Ablasi formal ada di WP-EXP.
      </div>
      <div className="compare-scroll">
        <table className="trace-table compare-table">
          <thead>
            <tr>
              <th>Field</th>
              {results.map((item) => <th key={item.variant}>{item.variant}</th>)}
            </tr>
          </thead>
          <tbody>
            <tr><td>Status</td>{results.map((item) => <td key={item.variant}>{item.status}</td>)}</tr>
            <tr><td>Answer</td>{results.map((item) => <td key={item.variant} className="trace-answer">{item.answer ?? item.error ?? '-'}</td>)}</tr>
            <tr><td>Evidence</td>{results.map((item) => <td key={item.variant} className="mono">{(item.evidence ?? []).join(', ') || '0 hasil'}</td>)}</tr>
            <tr><td>Model citations</td>{results.map((item) => <td key={item.variant} className="mono">{(item.citations ?? []).join(', ') || '0 hasil'}</td>)}</tr>
            <tr><td>Sufficiency / retry</td>{results.map((item) => {
              const attempt = item.trace?.attempts.at(-1);
              return <td key={item.variant}>{attempt?.sufficiency == null ? 'not recorded' : `${attempt.sufficiency.toFixed(3)} / ${attempt.retry_triggered ? 'retry' : 'no'}`}</td>;
            })}</tr>
            <tr><td>Tools</td>{results.map((item) => <td key={item.variant}>{(item.trace?.tool_calls ?? []).map((tool) => tool.tool).join(', ') || 'tidak ada'}</td>)}</tr>
            <tr><td>Verification</td>{results.map((item) => <td key={item.variant}>{(item.trace?.verification_attempts ?? []).map((attempt) => attempt.decision).join(', ') || 'tidak ada'}</td>)}</tr>
            <tr><td>Active / wall</td>{results.map((item) => {
              const timing = item.trace ? activeVersusWall(item.trace) : {};
              return <td key={item.variant}>{formatMs(timing.active)} / {formatMs(timing.wall)}</td>;
            })}</tr>
            <tr><td>Tokens</td>{results.map((item) => <td key={item.variant}>{item.trace?.answer ? formatTokens(item.trace.answer.prompt_tokens, item.trace.answer.completion_tokens) : '-'}</td>)}</tr>
            <tr><td>Trace</td>{results.map((item) => (
              <td key={item.variant}>
                {item.trace ? <button className="btn small" onClick={() => onInspect(item.trace!)}>Inspect</button> : '-'}
              </td>
            ))}</tr>
          </tbody>
        </table>
        {Object.keys(evidenceOverlap).length > 0 && (
          <p className="sub">
            Overlap evidence: {Object.entries(evidenceOverlap).map(([key, value]) => `${key}: ${value}`).join(' · ')}
          </p>
        )}
      </div>
    </div>
  );
}
