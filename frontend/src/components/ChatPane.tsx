import { useEffect, useRef } from 'react';
import type {
  Citation,
  Conversation,
  MetadataFilter,
  Mode,
  Settings,
} from '../types';
import { MODE_LABEL, strategyLabel, variantDetail } from '../lib/mode';
import { SUGGESTIONS } from '../mock/data';
import { Composer } from './Composer';
import { MessageBubble } from './MessageBubble';

interface ChatPaneProps {
  conversation: Conversation | null;
  mode: Mode;
  settings: Settings;
  variant?: string;
  filter?: MetadataFilter;
  backendError?: boolean;
  onSend: (text: string) => void;
  onOpenCitation: (citation: Citation) => void;
  onInspectTrace?: (traceId: string) => void;
}

function filterLabel(filter?: MetadataFilter): string {
  if (!filter) return '';
  const parts: string[] = [...filter.types];
  if (filter.generation) parts.push(`Gen ${filter.generation}`);
  return parts.join(' · ');
}

export function ChatPane({
  conversation,
  mode,
  settings,
  variant,
  filter,
  backendError,
  onSend,
  onOpenCitation,
  onInspectTrace,
}: ChatPaneProps) {
  const endRef = useRef<HTMLDivElement>(null);
  const messages = conversation?.messages ?? [];
  const disabled = false;
  const lastMessage = messages[messages.length - 1];

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: 'end' });
  }, [conversation?.id, messages.length, lastMessage?.pending]);

  return (
    <div className="win chat">
      <div className="win-title">
        <span>CHAT</span>
        <span title={variantDetail(variant ?? settings.variant)}>
          {variant ?? settings.variant} · {mode === 'off' ? 'NO RETRIEVAL' : MODE_LABEL[mode]} ·{' '}
          {strategyLabel(settings.strategy)}
        </span>
      </div>

      {backendError && (
        <div className="backend-error" role="alert">
          Backend disconnected. Check /api/health before sending a question.
        </div>
      )}

      {filterLabel(filter) && (
        <div className="filter-strip">
          <span>FILTER</span>
          <b>{filterLabel(filter)}</b>
        </div>
      )}

      <div className="messages" aria-live="polite">
        {messages.length === 0 ? (
          <div className="empty">
            <p className="empty-title">A wild question appeared!</p>
            <p className="empty-copy">
              Ask a question or try one of these examples.
            </p>
            <div className="suggestions">
              {SUGGESTIONS.map((suggestion) => (
                <button
                  key={suggestion}
                  type="button"
                  className="chip"
                  disabled={disabled}
                  onClick={() => onSend(suggestion)}
                >
                  {suggestion}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((message) => (
            <MessageBubble
              key={message.id}
              message={message}
              onOpenCitation={onOpenCitation}
              onInspect={onInspectTrace}
            />
          ))
        )}
        <div ref={endRef} />
      </div>

      <Composer disabled={disabled} onSend={onSend} />
    </div>
  );
}
