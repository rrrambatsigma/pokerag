import { useEffect, useRef, useState } from 'react';
import type { ExecutionTrace, AttemptTrace, CandidateTrace } from '../trace/types';
import { activeVersusWall, formatMs, formatTokens, rankChanges, stageMatrix } from '../trace/derive';
import { downloadTrace } from '../trace/parse';
import { getChunks, type ChunkDetail } from '../api/client';

type Section = 'overview' | 'retrieval' | 'generation' | 'tools' | 'verification' | 'config' | 'raw';

interface TraceInspectorProps {
  trace: ExecutionTrace | null;
  warnings: string[];
  onImport: (file: File) => void;
  error?: string | null;
}

function StatusBadge({ status }: { status: string }) {
  return <span className={`trace-status ${status}`}>{status}</span>;
}

function CandidateTable({
  title,
  rows,
  scoreLabel = 'score',
  showDelta,
  onLoadText,
}: {
  title: string;
  rows?: CandidateTrace[] | null;
  scoreLabel?: string;
  showDelta?: Map<string, { before?: number; after?: number }>;
  onLoadText?: (ids: string[]) => void;
}) {
  return (
    <div className="trace-table-wrap">
      <div className="trace-table-head">
        <strong>{title}</strong>
        <span>{rows == null ? 'not recorded' : `${rows.length} rows`}</span>
        {onLoadText && rows != null && rows.length > 0 && (
          <button className="btn small" onClick={() => onLoadText(rows.map((item) => item.chunk_id))}>
            Load text
          </button>
        )}
      </div>
      {rows == null ? (
        <p className="trace-empty">not recorded</p>
      ) : rows.length === 0 ? (
        <p className="trace-empty">0 results</p>
      ) : (
        <div className="trace-table-scroll">
          <table className="trace-table">
            <thead>
              <tr>
                <th>#</th>
                <th>chunk</th>
                <th>{scoreLabel}</th>
                {showDelta && <th>rank</th>}
                {rows[0]?.contributions && <th>contribution</th>}
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={`${row.chunk_id}-${row.rank}`}>
                  <td className="oc-num">{row.rank}</td>
                  <td className="mono">{row.chunk_id}</td>
                  <td className="oc-num">{row.score.toFixed(4)}</td>
                  {showDelta && (
                    <td className="oc-num">
                      {showDelta.get(row.chunk_id)?.before ?? '-'} → {showDelta.get(row.chunk_id)?.after ?? '-'}
                    </td>
                  )}
                  {row.contributions && (
                    <td>
                      <div className="rrf-bars">
                        {Object.entries(row.contributions).map(([source, value]) => (
                          <span key={source} title={`${source} ${value.toFixed(4)}`}>
                            <i className={source} style={{ width: `${Math.min(100, value * 600)}%` }} />
                            <b className="mono">{source}</b>
                          </span>
                        ))}
                      </div>
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function AttemptView({
  attempt,
  onLoadText,
}: {
  attempt: AttemptTrace;
  onLoadText: (ids: string[]) => void;
}) {
  const changes = rankChanges(attempt);
  return (
    <div className="trace-stack">
      <div className="trace-kv">
        <span>attempt {attempt.attempt}</span>
        <b>{attempt.reason}</b>
        <span>requested</span>
        <b>{attempt.requested_candidates}</b>
        <span>dedup kept/dropped</span>
        <b>{attempt.dedup_kept}/{attempt.dedup_dropped}</b>
        <span>duration</span>
        <b>{formatMs(attempt.timing?.duration_ms)}</b>
      </div>
      {attempt.subqueries.length === 0 && <p className="trace-empty">subquery not recorded</p>}
      {attempt.subqueries.map((subquery) => (
        <details key={subquery.subquery_id} className="trace-details" open>
          <summary>
            {subquery.subquery_id} · {subquery.text}
          </summary>
          <div className="trace-grid-2">
            <CandidateTable title="Dense" rows={subquery.dense?.hits ?? []} onLoadText={onLoadText} />
            <CandidateTable title="BM25" rows={subquery.bm25?.hits ?? []} onLoadText={onLoadText} />
          </div>
          {(subquery.dense_filter || subquery.bm25_filter) && (
            <div className="trace-filter">
              {(['dense_filter', 'bm25_filter'] as const).map((key) => {
                const filter = subquery[key];
                if (!filter) return null;
                return (
                  <span key={key}>
                    {key === 'dense_filter' ? 'Dense' : 'BM25'} kept {filter.kept}, removed {filter.removed}
                    {filter.removed_ids.length > 0 && <em> ({filter.removed_ids.join(', ')})</em>}
                  </span>
                );
              })}
            </div>
          )}
          <CandidateTable title="RRF penuh" rows={subquery.fused_full ?? []} scoreLabel="rrf" onLoadText={onLoadText} />
          <CandidateTable title="Selected RRF candidates" rows={subquery.fused_selected ?? []} scoreLabel="rrf" />
        </details>
      ))}
      {attempt.rerank ? (
        <>
          <CandidateTable
            title={`Reranker input · ${attempt.rerank.device ?? 'not recorded'} ${attempt.rerank.dtype ?? ''}`}
            rows={attempt.rerank.input}
          />
          <CandidateTable
            title="Reranker skor penuh"
            rows={attempt.rerank.sorted_full}
            scoreLabel="cross-encoder"
            showDelta={changes}
            onLoadText={onLoadText}
          />
          <CandidateTable title="Selected evidence" rows={attempt.rerank.selected} scoreLabel="cross-encoder" />
        </>
      ) : (
        <p className="trace-empty">reranking skipped</p>
      )}
      <div className="trace-kv">
        <span>sufficiency</span>
        <b>{attempt.sufficiency == null ? 'not recorded' : attempt.sufficiency.toFixed(4)}</b>
        <span>threshold</span>
        <b>{attempt.threshold == null ? 'not recorded' : attempt.threshold.toFixed(2)}</b>
        <span>retry</span>
        <b>{attempt.retry_triggered == null ? 'not recorded' : attempt.retry_triggered ? 'ya' : 'tidak'}</b>
        <span>new candidates</span>
        <b>{attempt.retry_new_candidates == null ? 'not recorded' : attempt.retry_new_candidates.length === 0 ? 'none' : attempt.retry_new_candidates.join(', ')}</b>
      </div>
      <CandidateTable title="Final evidence" rows={attempt.final_evidence} onLoadText={onLoadText} />
    </div>
  );
}

export function TraceInspector({ trace, warnings, onImport, error }: TraceInspectorProps) {
  const [section, setSection] = useState<Section>('overview');
  const [attemptIndex, setAttemptIndex] = useState(0);
  const [chunks, setChunks] = useState<Record<string, ChunkDetail>>({});
  const [chunkError, setChunkError] = useState<string | null>(null);
  const [chunkMeta, setChunkMeta] = useState<{
    identity: string;
    requested: number;
    batches: number;
    missing: string[];
  } | null>(null);
  const requestToken = useRef(0);

  useEffect(() => {
    requestToken.current += 1;
    setAttemptIndex(trace?.attempts.length ? trace.attempts.length - 1 : 0);
    setChunks({});
    setChunkError(null);
    setChunkMeta(null);
  }, [trace?.trace_id]);

  if (!trace) {
    return (
      <div className="win trace-inspector">
        <div className="win-title"><span>INSPECTOR</span><span>no trace yet</span></div>
        <div className="trace-empty">
          {error ?? 'Ask a question in Chat or import a JSON/JSONL trace.'}
          <label className="btn primary import-button">
            Import trace
            <input type="file" accept=".json,.jsonl" onChange={(event) => {
              const file = event.target.files?.[0];
              if (file) onImport(file);
              event.target.value = '';
            }} />
          </label>
        </div>
      </div>
    );
  }

  const timing = activeVersusWall(trace);
  const instrumentationErrors = trace.instrumentation_errors ?? [];
  const verificationAttempts = trace.verification_attempts ?? [];
  const resourceSamples = trace.resource_samples ?? [];
  const toolCalls = trace.tool_calls ?? [];
  const config = trace.effective_config as {
    corpus?: { snapshot?: string; index_version?: string };
    retrieval?: { strategy?: string };
    model?: { model_id?: string };
    adapter?: { path?: string } | null;
    verifier?: { enabled?: boolean };
    tools?: string[];
  };
  const attempt = trace.attempts[attemptIndex] ?? trace.attempts[0];

  const loadText = async (ids: string[]) => {
    const corpus = config.corpus ?? {};
    const retrievalCfg = config.retrieval ?? {};
    const snapshot = typeof corpus.snapshot === 'string' && corpus.snapshot ? corpus.snapshot : null;
    const strategy = typeof retrievalCfg.strategy === 'string' && retrievalCfg.strategy
      ? retrievalCfg.strategy
      : null;
    const indexVersion = typeof corpus.index_version === 'string' && corpus.index_version
      ? corpus.index_version
      : null;
    if (!snapshot || !strategy || !indexVersion) {
      setChunkError(
        'identitas corpus tidak lengkap di trace (snapshot, strategy, index version); teks tidak dimuat',
      );
      return;
    }
    const token = ++requestToken.current;
    try {
      const payload = await getChunks(ids, snapshot, strategy, indexVersion);
      if (token !== requestToken.current) return;
      setChunks((prev) => {
        const next = { ...prev };
        payload.items.forEach((item) => { next[item.chunk_id] = item; });
        return next;
      });
      setChunkMeta({
        identity: `${snapshot} · ${strategy} · ${indexVersion.slice(0, 12)}`,
        requested: payload.requested,
        batches: payload.batches,
        missing: payload.missing,
      });
      setChunkError(
        payload.missing.length ? `chunk tidak ditemukan: ${payload.missing.join(', ')}` : null,
      );
    } catch (problem) {
      if (token !== requestToken.current) return;
      setChunkError(problem instanceof Error ? problem.message : String(problem));
    }
  };

  const sectionButton = (value: Section, label: string) => (
    <button
      type="button"
      className={`tab ${section === value ? 'active' : ''}`.trim()}
      aria-pressed={section === value}
      onClick={() => setSection(value)}
    >
      {label}
    </button>
  );

  return (
    <div className="win trace-inspector">
      <div className="win-title">
        <span>INSPECTOR · {trace.variant}</span>
        <span>{trace.query_id ?? trace.trace_id.slice(0, 12)} · {trace.status}</span>
      </div>
      <div className="trace-head">
        <StatusBadge status={trace.status} />
        <span className={`trace-status ${trace.complete ? 'completed' : 'error'}`}>
          {trace.complete ? 'complete' : 'incomplete'}
        </span>
        <span>{trace.canonical ? 'ladder conforming' : 'overridden'}</span>
        <span>active {formatMs(timing.active)}</span>
        <span>wall {formatMs(timing.wall)}</span>
        <button className="btn small" onClick={() => downloadTrace(trace)}>Download JSON</button>
        <label className="btn small import-button">
          Import
          <input type="file" accept=".json,.jsonl" onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) onImport(file);
            event.target.value = '';
          }} />
        </label>
      </div>
      {warnings.map((warning) => (
        <div className="trace-warning" key={warning}>{warning}</div>
      ))}
      {instrumentationErrors.length > 0 && (
        <div className="trace-warning">
          Instrumentation: {instrumentationErrors.join('; ')}
        </div>
      )}
      {trace.error && <div className="trace-warning">Execution error: {trace.error}</div>}

      <div className="trace-timeline" role="list" aria-label="Timeline stage">
        {trace.events.map((event) => (
          <div key={event.event_id} className={`trace-event ${event.status}`} role="listitem">
            <b>{event.name}</b>
            <span>{event.status}</span>
            <em>{event.timing?.duration_ms == null ? '' : formatMs(event.timing.duration_ms)}</em>
          </div>
        ))}
      </div>

      <div className="tabs trace-tabs">
        {sectionButton('overview', 'Overview')}
        {sectionButton('retrieval', 'Retrieval')}
        {sectionButton('generation', 'Generation')}
        {sectionButton('tools', `Tools ${toolCalls?.length ?? 0}`)}
        {sectionButton('verification', `Verification ${verificationAttempts.length}`)}
        {sectionButton('config', 'Configuration')}
        {sectionButton('raw', 'Raw JSON')}
      </div>

      <div className="trace-body">
        {section === 'overview' && (
          <div className="trace-stack">
            <div className="trace-card">
              <h3>Execution pipeline</h3>
              <div className="trace-metrics">
              {[
                ['Active latency', formatMs(timing.active)],
                ['Input tokens', trace.answer?.prompt_tokens ?? 'Not recorded'],
                ['Output tokens', trace.answer?.completion_tokens ?? 'Not recorded'],
                ['Peak VRAM (MiB)', resourceSamples.length ? (Math.max(...resourceSamples.map(s => Number(s.cuda_peak_allocated_mb ?? 0))) || 'Not recorded') : 'Not recorded'],
              ].map(([label, value]) => <div className="trace-metric" key={label}><span>{label}</span><strong>{value}</strong></div>)}
              </div>
              <div className="stage-matrix">
                {stageMatrix(trace).map((stage) => (
                  <span key={stage.name} className={`trace-status ${stage.status}`}>
                    {stage.name}: {stage.status}
                  </span>
                ))}
              </div>
            </div>
            <div className="trace-card">
              <h3>Answer</h3>
              <p className="trace-answer">{trace.answer?.text ?? 'not recorded'}</p>
              <div className="trace-kv">
                <span>abstain</span><b>{trace.answer?.abstained == null ? 'not recorded' : String(trace.answer.abstained)}</b>
                <span>Internal verifier accepted (not a factual guarantee)</span><b>{trace.answer?.verified == null ? 'not recorded' : String(trace.answer.verified)}</b>
                <span>repairs</span><b>{trace.answer?.repairs ?? 'not recorded'}</b>
                <span>token</span><b>{formatTokens(trace.answer?.prompt_tokens, trace.answer?.completion_tokens)}</b>
              </div>
            </div>
            <div className="trace-card">
              <h3>Citations</h3>
              {trace.citations_detail == null ? (
                <p className="trace-empty">not recorded</p>
              ) : (
                <div className="citation-columns">
                  {(['retrieved', 'model', 'display_fallback'] as const).map((key) => {
                    const entries = trace.citations_detail?.[key];
                    return (
                      <div key={key}>
                        <strong>{({retrieved: "Retrieved passages", model: "Model citations", display_fallback: "Fallback citations"})[key]}</strong><div className="trace-evidence-count">{entries?.length ?? "Not recorded"}</div>
                        <details><summary>Chunk identifiers</summary><p className="mono">
                          {entries == null
                            ? 'not recorded'
                            : entries.map((item) => item.chunk_id).join(', ') || '0 results'}
                        </p></details>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
            <div className="trace-card">
              <h3>Timing and resources</h3>
              <div className="trace-kv">
                <span>active</span><b>{formatMs(timing.active)}</b>
                <span>wall</span><b>{formatMs(timing.wall)}</b>
                <span>retrieval</span><b>{formatMs(trace.run_timing?.retrieval_ms)}</b>
                <span>generation</span><b>{formatMs(trace.run_timing?.generation_ms)}</b>
              </div>
              {resourceSamples.length === 0 && <p className="trace-empty">not recorded</p>}
              <table className="trace-table">
                <thead><tr><th>label</th><th>scope</th><th>alloc</th><th>peak</th><th>total</th></tr></thead>
                <tbody>
                  {resourceSamples.map((sample, index) => (
                    <tr key={`${sample.label}-${index}`}>
                      <td>{String(sample.label)}</td>
                      <td>{String(sample.scope ?? 'unknown')}</td>
                      <td className="oc-num">{String(sample.cuda_allocated_mb ?? 'not recorded')}</td>
                      <td className="oc-num">{String(sample.cuda_peak_allocated_mb ?? 'not recorded')}</td>
                      <td className="oc-num">{String(sample.cuda_device_total_mb ?? 'not recorded')}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {section === 'retrieval' && (
          <div className="trace-stack">
            <div className="tabs">
              {trace.attempts.map((item, index) => (
                <button key={item.attempt_id} type="button" className={`tab ${attemptIndex === index ? 'active' : ''}`.trim()} onClick={() => setAttemptIndex(index)}>
                  {item.reason} {item.attempt}
                </button>
              ))}
            </div>
            {attempt ? <AttemptView attempt={attempt} onLoadText={loadText} /> : <p className="trace-empty">retrieval not recorded</p>}
            {chunkMeta && (
              <div className="trace-filter">
                <span>identitas {chunkMeta.identity}</span>
                <span>{chunkMeta.requested} id · {chunkMeta.batches} batch</span>
                {chunkMeta.missing.length > 0 && (
                  <span>missing {chunkMeta.missing.length}: {chunkMeta.missing.join(', ')}</span>
                )}
              </div>
            )}
            {Object.keys(chunks).length > 0 && (
              <div className="trace-card">
                <h3>Passage text</h3>
                {Object.values(chunks).map((chunk) => (
                  <details key={chunk.chunk_id} className="trace-details">
                    <summary>{chunk.chunk_id} · {chunk.doc_id} · [{chunk.heading_path.join(' › ')}]</summary>
                    <p className="trace-passage">{chunk.text}</p>
                    {chunk.url && <a href={chunk.url} target="_blank" rel="noreferrer">Source</a>}
                  </details>
                ))}
              </div>
            )}
            {chunkError && <div className="trace-warning">{chunkError}</div>}
          </div>
        )}

        {section === 'generation' && (
          <div className="trace-stack">
            {trace.generation_calls.length === 0 && <p className="trace-empty">0 model call</p>}
            {trace.generation_calls.map((call) => (
              <details key={call.call_id} className="trace-card trace-details" open>
                <summary>
                  <b>{call.kind}</b> · {formatMs(call.timing?.duration_ms)} · {formatTokens(call.prompt_tokens, call.completion_tokens)}
                  {call.truncated && <span className="trace-warning"> truncated {call.stored_chars}/{call.original_chars}</span>}
                </summary>
                <div className="trace-kv">
                  <span>model</span><b>{call.model_id ?? 'not recorded'}</b>
                  <span>parse</span><b>{call.parse_mode ?? 'not recorded'}</b>
                  <span>max tokens</span><b>{call.max_new_tokens ?? 'not recorded'}</b>
                  <span>adapter available/requested/active</span>
                  <b>{String(call.adapter_available)} / {String(call.adapter_requested)} / {String(call.adapter_active)}</b>
                  <span>seed/temperature</span>
                  <b>{String(call.sampling?.seed ?? 'not recorded')} / {String(call.sampling?.temperature ?? 'not recorded')}</b>
                </div>
                <details className="trace-details">
                  <summary>Messages ({call.messages.length})</summary>
                  {call.messages.map((message, index) => (
                    <pre key={index} className="trace-pre">{message.role}: {message.content}</pre>
                  ))}
                </details>
                <details className="trace-details">
                  <summary>Raw output</summary>
                  <pre className="trace-pre">{call.raw_output ?? 'not recorded'}</pre>
                </details>
                <details className="trace-details">
                  <summary>Parsed</summary>
                  <pre className="trace-pre">{JSON.stringify(call.parsed, null, 2)}</pre>
                </details>
              </details>
            ))}
          </div>
        )}

        {section === 'tools' && (
          <div className="trace-stack">
            {trace.tool_calls == null && <p className="trace-empty">not recorded</p>}
            {toolCalls.length === 0 && trace.tool_calls != null && (
              <p className="trace-empty">0 tool call</p>
            )}
            {toolCalls.map((tool, index) => (
              <div key={`${tool.tool}-${index}`} className="trace-card">
                <h3>{tool.tool} · {tool.trigger ?? 'unknown'}</h3>
                <div className="trace-kv">
                  <span>authorized</span><b>{String(tool.authorized)}</b>
                  <span>ok</span><b>{String(tool.ok)}</b>
                  <span>elapsed</span><b>{formatMs(tool.elapsed_ms)}</b>
                </div>
                {tool.error && <div className="trace-warning">{tool.error}</div>}
                <pre className="trace-pre">{JSON.stringify(tool.arguments, null, 2)}</pre>
                <pre className="trace-pre">{JSON.stringify(tool.data, null, 2)}</pre>
              </div>
            ))}
          </div>
        )}

        {section === 'verification' && (
          <div className="trace-stack">
            {trace.verification_attempts == null && <p className="trace-empty">not recorded</p>}
            {verificationAttempts.length === 0 && trace.verification_attempts != null && (
              <p className="trace-empty">0 verifikasi</p>
            )}
            {verificationAttempts.map((item) => (
              <div key={item.attempt_id} className="trace-card">
                <h3>Attempt {item.attempt} · {item.decision ?? 'not recorded'}</h3>
                <div className="trace-kv">
                  <span>model call</span><b className="mono">{item.model_call_id ?? 'not recorded'}</b>
                  <span>candidate call</span><b className="mono">{item.candidate_call_id ?? 'not recorded'}</b>
                  <span>tool consistent</span><b>{String(item.tool_consistent)}</b>
                  <span>repair</span><b>{item.repair_index ?? 'not recorded'}</b>
                </div>
                <pre className="trace-pre">{JSON.stringify(item.verdict, null, 2)}</pre>
                <pre className="trace-pre">{JSON.stringify(item.temporal, null, 2)}</pre>
              </div>
            ))}
          </div>
        )}

        {section === 'config' && (
          <div className="trace-stack">
            <div className="trace-card">
              <h3>Effective configuration</h3>
              <div className="trace-kv">
                <span>variant</span><b>{String((trace.effective_config as { variant?: string }).variant ?? trace.variant)}</b>
                <span>model</span><b>{config.model?.model_id ?? 'not recorded'}</b>
                <span>adapter</span><b>{config.adapter?.path ?? 'none'}</b>
                <span>tools</span><b>{(config.tools ?? []).join(', ') || 'none'}</b>
                <span>verifier</span><b>{String(config.verifier?.enabled ?? 'not recorded')}</b>
              </div>
              <pre className="trace-pre">{JSON.stringify(trace.effective_config, null, 2)}</pre>
            </div>
          </div>
        )}

        {section === 'raw' && (
          <pre className="trace-pre raw-json">{JSON.stringify(trace, null, 2)}</pre>
        )}
      </div>
    </div>
  );
}
