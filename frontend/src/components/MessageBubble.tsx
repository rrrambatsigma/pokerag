import type { Citation, Message, ToolCallTrace } from '../types';
import { SourceList } from './Citations';

function toolStatus(trace: ToolCallTrace): { label: string; tone: string } {
  if (!trace.authorized) return { label: 'DENIED', tone: 'bad' };
  if (trace.error === 'duplicate_call') return { label: 'DUPLICATE', tone: 'warn' };
  if (!trace.ok) return { label: 'ERROR', tone: 'warn' };
  return { label: 'OK', tone: 'good' };
}

function temporalTone(status?: string): string {
  if (status === 'match') return 'good';
  if (status === 'mismatch') return 'bad';
  if (status === 'unverified') return 'warn';
  return 'plain';
}

interface MessageBubbleProps {
  message: Message;
  onOpenCitation: (citation: Citation) => void;
  onInspect?: (traceId: string) => void;
}

export function MessageBubble({ message, onOpenCitation, onInspect }: MessageBubbleProps) {
  if (message.role === 'user') {
    return <div className="bubble user">{message.text}</div>;
  }

  const citations = message.citations ?? [];

  return (
    <div className="assistant-block">
      <div className={`bubble bot ${message.pending ? 'pending' : 'done'}${message.error ? ' error' : ''}`.trim()}>
        <div className="speaker">POKéDEX</div>
        {message.pending ? (
          <span className="dots" aria-label="Generating answer">
            <i />
            <i />
            <i />
          </span>
        ) : (
          <p className="answer">{message.text}</p>
        )}
        {!message.pending && (message.toolCalls?.length ?? 0) > 0 && (
          <div className="tool-trace">
            <div className="tool-badges">
              {message.toolCalls?.map((trace, index) => {
                const status = toolStatus(trace);
                return (
                  <span key={`${trace.tool}-${index}`} className={`tool-badge ${status.tone}`}>
                    {trace.tool} · {status.label}
                  </span>
                );
              })}
              {message.temporal && message.temporal.status !== 'not_applicable' && (
                <span className={`tool-badge ${temporalTone(message.temporal.status)}`}>
                  TEMPORAL {message.temporal.status.toUpperCase()}
                </span>
              )}
              {message.verification && (
                <span
                  className={`tool-badge ${message.verification.supported ? 'good' : 'bad'}`}
                >
                  {message.verification.supported ? 'VERIFIED' : 'UNVERIFIED'}
                </span>
              )}
            </div>
            <details className="tool-detail">
              <summary>Tool trace</summary>
              <pre>{JSON.stringify(message.toolCalls, null, 2)}</pre>
              {message.authorization && (
                <pre>{JSON.stringify(message.authorization, null, 2)}</pre>
              )}
              {message.temporal?.reason && <p>{message.temporal.reason}</p>}
              {message.verification?.reason && <p>{message.verification.reason}</p>}
            </details>
          </div>
        )}

        {!message.pending && message.traceId && onInspect && (
          <div className="answer-actions">
            <button className="btn small" onClick={() => onInspect(message.traceId!)}>
              Inspect trace
            </button>
          </div>
        )}

        {!message.pending && citations.length > 0 && (
          <div className="cites">
            {citations.map((citation, index) => (
              <button
                key={citation.chunkId}
                type="button"
                className={`cite ${index % 2 === 1 ? 'c2' : ''}`.trim()}
                onClick={() => onOpenCitation(citation)}
                aria-label={`Sumber ${citation.n}: ${citation.title}`}
              >
                {citation.n}
              </button>
            ))}
          </div>
        )}
      </div>

      {!message.pending && citations.length > 0 && (
        <SourceList citations={citations} onOpen={onOpenCitation} />
      )}
    </div>
  );
}
