import { useState } from 'react';
import { ChatPane } from './components/ChatPane';
import { ComparePage } from './components/ComparePage';
import { HistorySidebar } from './components/HistorySidebar';
import { SettingsPage } from './components/SettingsPage';
import { SourceModal } from './components/SourceModal';
import { TopBar } from './components/TopBar';
import { TraceInspector } from './components/TraceInspector';
import { useChatStore } from './hooks/useChatStore';
import { variantMode } from './lib/mode';
import { SNAPSHOT } from './mock/data';
import { parseTraceFile } from './trace/parse';
import type { ExecutionTrace } from './trace/types';
import type { Citation, Tab } from './types';

interface TraceEntry {
  trace: ExecutionTrace;
  warnings: string[];
  source: string;
}

export default function App() {
  const { state, health, healthError, newChat, selectChat, deleteChat, updateSettings, send } =
    useChatStore();
  const [tab, setTab] = useState<Tab>('chat');
  const [citation, setCitation] = useState<Citation | null>(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [traces, setTraces] = useState<Record<string, TraceEntry>>({});
  const [selectedTrace, setSelectedTrace] = useState<string | null>(null);
  const [importChoices, setImportChoices] = useState<TraceEntry[] | null>(null);
  const [importErrors, setImportErrors] = useState<string[]>([]);

  const effectiveVariant = health?.pinned ? health.variant : state.settings.variant;
  const mode = variantMode(effectiveVariant);
  const active = state.conversations.find((conversation) => conversation.id === state.activeId) ?? null;
  const selected = selectedTrace ? traces[selectedTrace] ?? null : null;

  const addTrace = (
    trace: ExecutionTrace,
    warnings: string[] = [],
    source = 'chat',
    open = true,
  ) => {
    setTraces((prev) => ({ ...prev, [trace.trace_id]: { trace, warnings, source } }));
    setSelectedTrace(trace.trace_id);
    if (open) setTab('inspector');
  };

  const handleNew = () => {
    newChat();
    setTab('chat');
    setHistoryOpen(false);
  };

  const handleSend = (text: string) => {
    send(text, state.settings, (messageId, trace) => {
      void messageId;
      addTrace(trace, trace.complete ? [] : ['trace ditandai tidak lengkap'], 'chat', false);
    });
    setTab('chat');
  };

  const handleInspect = (traceId: string) => {
    if (traces[traceId]) {
      setSelectedTrace(traceId);
      setTab('inspector');
    }
  };

  const handleImport = async (file: File) => {
    const result = await parseTraceFile(file);
    setImportErrors(result.errors);
    if (result.traces.length === 0) return;
    const entries = result.traces.map((item) => ({
      trace: item.trace,
      warnings: item.warnings,
      source: result.source,
    }));
    if (entries.length === 1) {
      addTrace(entries[0].trace, entries[0].warnings, entries[0].source);
      return;
    }
    setImportChoices(entries);
  };

  return (
    <div className="app">
      <TopBar
        mode={mode}
        docs={SNAPSHOT.docs}
        tab={tab}
        variant={effectiveVariant}
        onTab={setTab}
        onOpenHistory={() => setHistoryOpen(true)}
      />

      {importErrors.length > 0 && (
        <div className="trace-warning" role="alert">
          Impor: {importErrors.join('; ')}
        </div>
      )}

      <div className={`layout ${tab === 'chat' ? '' : 'wide'}`.trim()}>
        {tab === 'chat' && (
          <HistorySidebar
            conversations={state.conversations}
            activeId={state.activeId}
            open={historyOpen}
            onSelect={selectChat}
            onNew={handleNew}
            onDelete={deleteChat}
            onClose={() => setHistoryOpen(false)}
          />
        )}

        <main className="main">
          <section className={`page ${tab === 'chat' ? 'active' : ''}`.trim()} role="tabpanel" aria-label="Chat">
            <ChatPane
              conversation={active}
              mode={mode}
              settings={state.settings}
              variant={effectiveVariant}
              filter={health?.filter ? state.settings.filter : undefined}
              backendError={healthError}
              onSend={handleSend}
              onOpenCitation={setCitation}
              onInspectTrace={handleInspect}
            />
          </section>

          <section className={`page ${tab === 'inspector' ? 'active' : ''}`.trim()} role="tabpanel" aria-label="Inspector">
            <TraceInspector
              trace={selected?.trace ?? null}
              warnings={selected?.warnings ?? []}
              error={importErrors[0] ?? null}
              onImport={handleImport}
            />
          </section>

          <section className={`page ${tab === 'compare' ? 'active' : ''}`.trim()} role="tabpanel" aria-label="Compare">
            <ComparePage health={health} settings={state.settings} onInspect={(trace) => addTrace(trace, [], 'compare')} />
          </section>

          <section className={`page ${tab === 'settings' ? 'active' : ''}`.trim()} role="tabpanel" aria-label="Setelan">
            <SettingsPage
              settings={state.settings}
              health={health}
              effectiveVariant={effectiveVariant}
              onChange={updateSettings}
            />
          </section>
        </main>
      </div>

      {importChoices && (
        <div className="trace-import-overlay" role="dialog" aria-label="Pilih trace">
          <div className="trace-import-dialog">
            <h3>Pilih trace dari {importChoices[0]?.source}</h3>
            <div className="trace-import-list">
              {importChoices.map((entry) => (
                <button
                  key={entry.trace.trace_id}
                  className="btn"
                  onClick={() => {
                    addTrace(entry.trace, entry.warnings, entry.source);
                    setImportChoices(null);
                  }}
                >
                  {entry.trace.variant} · {entry.trace.query_id ?? entry.trace.trace_id.slice(0, 10)} · {entry.trace.status}
                </button>
              ))}
            </div>
            <button className="btn" onClick={() => setImportChoices(null)}>Batal</button>
          </div>
        </div>
      )}

      {citation && <SourceModal citation={citation} onClose={() => setCitation(null)} />}
    </div>
  );
}
