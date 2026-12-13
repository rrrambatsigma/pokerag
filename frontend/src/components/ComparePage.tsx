import { useEffect, useMemo, useRef, useState } from 'react';
import type { HealthInfo, Settings } from '../types';
import type { ExecutionTrace } from '../trace/types';
import { askApi } from '../api/client';
import { formatMs, formatTokens, observedComponents, stageMatrix } from '../trace/derive';
import { parseTrace } from '../trace/parse';

type CompareStatus = 'pending' | 'running' | 'done' | 'error' | 'stopped' | 'aborted';

interface CompareResult {
  variant: string;
  status: CompareStatus;
  answer?: string;
  trace?: ExecutionTrace;
  warnings: string[];
  error?: string;
}

interface ComparePageProps {
  health: HealthInfo | null;
  settings: Settings;
  onInspect: (trace: ExecutionTrace, warnings: string[]) => void;
}

interface EffectiveConfigView {
  model?: { model_id?: string };
  adapter?: { path?: string } | null;
  verifier?: { enabled?: boolean };
  tools?: string[];
  retrieval?: {
    mode?: string;
    strategy?: string;
    top_k?: number;
    dense_search?: string;
    filter_allowed?: boolean;
  };
  corpus?: { snapshot?: string; index_version?: string };
}

function configView(trace?: ExecutionTrace): EffectiveConfigView | null {
  return (trace?.effective_config as EffectiveConfigView | undefined) ?? null;
}

function citations(trace?: ExecutionTrace) {
  return {
    model: trace?.citations_detail?.model.map((item) => item.chunk_id) ?? null,
    fallback: trace?.citations_detail?.display_fallback.map((item) => item.chunk_id) ?? null,
  };
}

function finalSufficiency(trace?: ExecutionTrace): number | null {
  if (!trace) return null;
  if (trace.retrieval?.sufficiency != null) return trace.retrieval.sufficiency;
  const attempts = [...trace.attempts].reverse();
  return attempts.find((attempt) => attempt.sufficiency != null)?.sufficiency ?? null;
}

/** Retry may have happened even when the final attempt did not trigger again. */
function retried(trace?: ExecutionTrace): boolean | null {
  if (!trace) return null;
  if (trace.retrieval?.retried != null) return trace.retrieval.retried;
  if (trace.attempts.length === 0) return null;
  if (trace.attempts.some((attempt) => attempt.retry_triggered === true)) return true;
  if (trace.attempts.some((attempt) => attempt.reason === 'retry')) return true;
  return false;
}

function filterView(trace?: ExecutionTrace): { key: string; label: string } | null {
  if (!trace || !trace.retrieval) return null;
  if (trace.retrieval.filters == null) return { key: 'none', label: 'tidak ada filter' };
  const label = JSON.stringify(trace.retrieval.filters);
  return { key: label, label };
}

const STAGES = ['planning', 'retrieval', 'sufficiency', 'generation', 'tools', 'verification', 'citations'];
const COMPONENTS = [
  'dense',
  'bm25',
  'rrf',
  'rerank',
  'sufficiency',
  'retry',
  'generation',
  'tools',
  'verification',
  'temporal',
  'citations',
];

export function ComparePage({ health, settings, onInspect }: ComparePageProps) {
  const variants = health?.selectable_variants ?? [];
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState<string[]>([]);
  const [results, setResults] = useState<CompareResult[]>([]);
  const [running, setRunning] = useState(false);
  const stopRequested = useRef(false);
  const controller = useRef<AbortController | null>(null);

  useEffect(() => {
    setSelected((prev) => {
      const valid = prev.filter((item) => variants.includes(item));
      if (valid.length >= Math.min(2, variants.length)) return valid;
      const preferred = ['B3', 'B4'].filter((item) => variants.includes(item));
      return preferred.length > 0 ? preferred : variants.slice(0, 2);
    });
  }, [health?.variant, variants.join(',')]);

  useEffect(
    () => () => {
      stopRequested.current = true;
      controller.current?.abort();
    },
    [],
  );

  const overlap = useMemo(() => {
    const entries: Record<string, number> = {};
    const done = results.filter((item) => item.trace);
    done.forEach((left, index) => {
      done.forEach((right, other) => {
        if (other <= index) return;
        const a = new Set((left.trace?.attempts.at(-1)?.final_evidence ?? []).map((item) => item.chunk_id));
        const b = new Set((right.trace?.attempts.at(-1)?.final_evidence ?? []).map((item) => item.chunk_id));
        entries[`${left.variant}-${right.variant}`] = [...a].filter((id) => b.has(id)).length;
      });
    });
    return entries;
  }, [results]);

  const toggle = (variant: string) => {
    setSelected((prev) =>
      prev.includes(variant) ? prev.filter((item) => item !== variant) : [...prev, variant],
    );
  };

  const update = (variant: string, patch: Partial<CompareResult>) => {
    setResults((prev) =>
      prev.map((item) => (item.variant === variant ? { ...item, ...patch } : item)),
    );
  };

  const run = async () => {
    const text = query.trim();
    if (!text || running || selected.length === 0 || variants.length === 0) return;
    stopRequested.current = false;
    controller.current = new AbortController();
    const chosen = [...selected].sort(
      (left, right) => variants.indexOf(left) - variants.indexOf(right),
    );
    setRunning(true);
    setResults(chosen.map((variant) => ({ variant, status: 'pending', warnings: [] })));
    for (const variant of chosen) {
      if (stopRequested.current) {
        update(variant, { status: 'stopped' });
        continue;
      }
      update(variant, { status: 'running' });
      try {
        const answer = await askApi(text, { ...settings, variant: variant as Settings['variant'] }, {
          includeTrace: true,
          signal: controller.current.signal,
        });
        let trace: ExecutionTrace | undefined;
        let warnings: string[] = [];
        let error: string | undefined;
        if (answer.trace) {
          try {
            const parsed = parseTrace(answer.trace, `compare ${variant}`);
            trace = parsed.trace;
            warnings = parsed.warnings;
          } catch (problem) {
            error = problem instanceof Error ? problem.message : String(problem);
          }
        } else {
          error = 'trace tidak dikembalikan backend';
        }
        update(variant, {
          status: error ? 'error' : 'done',
          answer: answer.text,
          trace,
          warnings,
          error,
        });
      } catch (problem) {
        const aborted = problem instanceof DOMException && problem.name === 'AbortError';
        update(variant, {
          status: aborted ? 'aborted' : 'error',
          error: aborted
            ? 'penantian klien dibatalkan; inferensi backend tidak dapat dihentikan'
            : problem instanceof Error
              ? problem.message
              : String(problem),
          warnings: [],
        });
        if (aborted) {
          stopRequested.current = true;
        }
      }
    }
    setResults((prev) =>
      prev.map((item) => (item.status === 'pending' ? { ...item, status: 'stopped' } : item)),
    );
    setRunning(false);
    controller.current = null;
  };

  const stop = () => {
    stopRequested.current = true;
  };

  const unavailable = !health || variants.length === 0;
  const filters = results.map((item) => filterView(item.trace));
  const filterKeys = [...new Set(filters.map((value) => value?.key).filter(Boolean))];
  const filterDiffers = filterKeys.length > 1;

  return (
    <div className="win compare-page">
      <div className="win-title">
        <span>COMPARE</span>
        <span>{running ? 'berjalan berurutan' : `${selected.length} varian dipilih`}</span>
      </div>
      {unavailable && (
        <div className="trace-warning" role="alert">
          Perbandingan tidak tersedia: backend atau daftar varian belum diketahui.
        </div>
      )}
      <div className="compare-controls">
        <textarea
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          rows={2}
          placeholder="Pertanyaan yang sama untuk semua varian"
          aria-label="Pertanyaan perbandingan"
          disabled={running || unavailable}
        />
        <div className="compare-variants">
          {variants.map((variant) => (
            <label key={variant} className="compare-check">
              <input
                type="checkbox"
                checked={selected.includes(variant)}
                onChange={() => toggle(variant)}
                disabled={running || unavailable}
              />
              {variant}
              {variant === 'B5' && <span className="pill">pilot SFT v1</span>}
            </label>
          ))}
        </div>
        <div className="answer-actions">
          <button className="btn primary" onClick={run} disabled={running || unavailable || !query.trim() || selected.length === 0}>
            Jalankan
          </button>
          <button className="btn" onClick={stop} disabled={!running}>Stop</button>
          <span className="sub">
            Stop menunggu varian yang sedang berjalan selesai, menyimpan hasil dan trace-nya, lalu
            menandai varian berikutnya sebagai stopped. Inferensi backend yang sudah berjalan tidak
            dibatalkan. Menutup halaman hanya memutus penantian klien.
          </span>
        </div>
      </div>
      <div className="compare-note">
        Perbandingan varian ladder bersifat bundled, bukan ablasi kausal. Setiap kolom memakai trace
        independen dan matrix komponen diambil dari trace aktual, bukan dari label varian. Ablasi
        formal ada di WP-EXP.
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
            <tr>
              <td>Status hasil</td>
              {results.map((item) => (
                <td key={item.variant}>
                  <span className={`trace-status ${item.status === 'done' ? 'completed' : item.status}`}>{item.status}</span>
                </td>
              ))}
            </tr>
            <tr><td>Trace id</td>{results.map((item) => (
              <td key={item.variant} className="mono">
                {item.trace ? item.trace.trace_id.slice(0, 12) : 'not recorded'}
              </td>
            ))}</tr>
            <tr><td>Trace status</td>{results.map((item) => (
              <td key={item.variant}>{item.trace ? item.trace.status : 'not recorded'}</td>
            ))}</tr>
            <tr><td>Answer</td>{results.map((item) => (
              <td key={item.variant} className="trace-answer">
                {item.answer ?? item.error ?? (item.status === 'pending' || item.status === 'running' ? '…' : 'not recorded')}
              </td>
            ))}</tr>
            <tr><td>Abstain</td>{results.map((item) => (
              <td key={item.variant}>
                {item.trace?.answer?.abstained == null ? 'not recorded' : String(item.trace.answer.abstained)}
              </td>
            ))}</tr>
            <tr><td>Variant / mode / strategy / top-k</td>{results.map((item) => {
              const config = configView(item.trace);
              return (
                <td key={item.variant} className="mono">
                  {!item.trace
                    ? 'not recorded'
                    : `${item.trace.variant} · ${config?.retrieval?.mode ?? 'not recorded'} · ${config?.retrieval?.strategy ?? 'not recorded'} · ${config?.retrieval?.top_k ?? 'not recorded'}`}
                </td>
              );
            })}</tr>
            <tr><td>Model / adapter / verifier / tools</td>{results.map((item) => {
              const config = configView(item.trace);
              if (!item.trace || !config) return <td key={item.variant}>not recorded</td>;
              return (
                <td key={item.variant} className="mono">
                  {`${config.model?.model_id ?? 'not recorded'} · ${config.adapter?.path ?? 'tanpa adapter'} · verifier ${String(config.verifier?.enabled ?? 'not recorded')} · ${(config.tools ?? []).join(', ') || 'tanpa tools'}`}
                </td>
              );
            })}</tr>
            <tr><td>Filter metadata</td>{results.map((item) => (
              <td key={item.variant} className="mono">
                {item.trace == null ? 'not recorded' : filters[results.indexOf(item)]?.label ?? 'not recorded'}
              </td>
            ))}</tr>
            <tr><td>Filter berbeda</td>{results.map((item) => (
              <td key={item.variant}>{item.trace == null ? 'not recorded' : filterDiffers ? 'ya' : 'tidak'}</td>
            ))}</tr>
            <tr><td>Evidence</td>{results.map((item) => {
              if (!item.trace) return <td key={item.variant}>not recorded</td>;
              const evidence = item.trace.attempts.at(-1)?.final_evidence;
              return (
                <td key={item.variant} className="mono">
                  {evidence == null ? 'not recorded' : evidence.map((candidate) => candidate.chunk_id).join(', ') || '0 hasil'}
                </td>
              );
            })}</tr>
            <tr><td>Model citations</td>{results.map((item) => {
              const value = citations(item.trace).model;
              return <td key={item.variant} className="mono">{!item.trace ? 'not recorded' : value == null ? 'not recorded' : value.join(', ') || '0 hasil'}</td>;
            })}</tr>
            <tr><td>Display fallback</td>{results.map((item) => {
              const value = citations(item.trace).fallback;
              return <td key={item.variant} className="mono">{!item.trace ? 'not recorded' : value == null ? 'not recorded' : value.join(', ') || '0 hasil'}</td>;
            })}</tr>
            <tr><td>Final sufficiency / retry</td>{results.map((item) => {
              const value = finalSufficiency(item.trace);
              const retry = retried(item.trace);
              return (
                <td key={item.variant}>
                  {item.trace
                    ? `${value == null ? 'not recorded' : value.toFixed(4)} / ${retry == null ? 'not recorded' : retry ? 'retry' : 'tanpa retry'}`
                    : 'not recorded'}
                </td>
              );
            })}</tr>
            <tr><td>Tools</td>{results.map((item) => {
              if (!item.trace) return <td key={item.variant}>not recorded</td>;
              const calls = item.trace.tool_calls;
              return <td key={item.variant}>{calls == null ? 'not recorded' : calls.map((tool) => tool.tool).join(', ') || '0 tool'}</td>;
            })}</tr>
            <tr><td>Verification</td>{results.map((item) => {
              if (!item.trace) return <td key={item.variant}>not recorded</td>;
              const attempts = item.trace.verification_attempts;
              return <td key={item.variant}>{attempts == null ? 'not recorded' : attempts.map((attempt) => attempt.decision ?? 'not recorded').join(', ') || '0 verifikasi'}</td>;
            })}</tr>
            <tr><td>Active / wall</td>{results.map((item) => (
              <td key={item.variant}>{item.trace ? `${formatMs(item.trace.run_timing?.active_ms)} / ${formatMs(item.trace.run_timing?.elapsed_wall_ms)}` : 'not recorded'}</td>
            ))}</tr>
            <tr><td>Tokens</td>{results.map((item) => (
              <td key={item.variant}>{item.trace?.answer ? formatTokens(item.trace.answer.prompt_tokens, item.trace.answer.completion_tokens) : 'not recorded'}</td>
            ))}</tr>
            <tr><td>Inspect</td>{results.map((item) => (
              <td key={item.variant}>
                {item.trace ? (
                  <button className="btn small" onClick={() => onInspect(item.trace!, item.warnings)}>Inspect</button>
                ) : '-'}
              </td>
            ))}</tr>
            {results.some((item) => item.warnings.length > 0 || item.error) && (
              <tr><td>Warnings / error</td>{results.map((item) => (
                <td key={item.variant}>{[...item.warnings, item.error].filter(Boolean).join('; ') || '-'}</td>
              ))}</tr>
            )}
            <tr><td>Trace stages</td>{results.map((item) => {
              if (!item.trace) return <td key={item.variant}>not recorded</td>;
              return (
                <td key={item.variant} className="mono">
                  {item.trace.stages == null ? 'not recorded' : stageMatrix(item.trace).map((stage) => `${stage.name}:${stage.status}`).join(' · ')}
                </td>
              );
            })}</tr>
            {STAGES.map((stage) => (
              <tr key={`stage-${stage}`}>
                <td>stage · {stage}</td>
                {results.map((item) => {
                  if (!item.trace) return <td key={item.variant}>not recorded</td>;
                  const status = (item.trace.stages ?? []).find((entry) => entry.name === stage)?.status;
                  return <td key={item.variant}>{status ?? <span className="trace-status not_recorded">not_recorded</span>}</td>;
                })}
              </tr>
            ))}
            {COMPONENTS.map((component) => (
              <tr key={`component-${component}`}>
                <td>component · {component}</td>
                {results.map((item) => {
                  if (!item.trace) return <td key={item.variant}>not recorded</td>;
                  const observed = observedComponents(item.trace).find((entry) => entry.name === component)?.observed;
                  return (
                    <td key={item.variant}>
                      <span className={`trace-status ${observed ? 'completed' : 'not_recorded'}`}>
                        {observed ? 'observed' : 'not observed'}
                      </span>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
        {Object.keys(overlap).length > 0 && (
          <p className="sub">
            Overlap evidence: {Object.entries(overlap).map(([key, value]) => `${key}: ${value}`).join(' · ')}
          </p>
        )}
      </div>
    </div>
  );
}
