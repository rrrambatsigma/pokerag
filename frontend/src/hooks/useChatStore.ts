import { useCallback, useEffect, useState } from 'react';
import type { Citation, HealthInfo, Message, Settings, UiState } from '../types';
import { modeFromSettings } from '../lib/mode';
import { emptyConversation, newId, titleFromText } from '../lib/conversations';
import { loadState, saveState } from '../lib/storage';
import { askApi, getHealth } from '../api/client';
import type { ExecutionTrace } from '../trace/types';

export function useChatStore() {
  const [state, setState] = useState<UiState>(() => loadState());
  const [healthError, setHealthError] = useState(false);
  useEffect(() => {
    saveState(state);
  }, [state]);

  useEffect(() => {
    let alive = true;
    getHealth()
      .then((health: HealthInfo) => {
        if (!alive) return;
        setHealthError(false);
        setState((prev) => ({ ...prev, health }));
      })
      .catch(() => {
        if (!alive) return;
        setHealthError(true);
        setState((prev) => ({ ...prev, health: null }));
      });
    return () => {
      alive = false;
    };
  }, []);

  const newChat = useCallback(() => {
    const conversation = emptyConversation();
    setState((prev) => ({
      ...prev,
      conversations: [conversation, ...prev.conversations],
      activeId: conversation.id,
    }));
    return conversation.id;
  }, []);

  const selectChat = useCallback((id: string) => {
    setState((prev) => ({ ...prev, activeId: id }));
  }, []);

  const deleteChat = useCallback((id: string) => {
    setState((prev) => {
      const conversations = prev.conversations.filter((conversation) => conversation.id !== id);

      if (conversations.length === 0) {
        const replacement = emptyConversation();
        return { ...prev, conversations: [replacement], activeId: replacement.id };
      }

      const activeId =
        prev.activeId === id
          ? [...conversations].sort((left, right) => right.updatedAt - left.updatedAt)[0].id
          : prev.activeId;

      return { ...prev, conversations, activeId };
    });
  }, []);

  const updateSettings = useCallback((patch: Partial<Settings>) => {
    setState((prev) => ({ ...prev, settings: { ...prev.settings, ...patch } }));
  }, []);

  const send = useCallback(
    async (
      text: string,
      settings: Settings,
      onTrace?: (messageId: string, trace: ExecutionTrace) => void,
    ) => {
      const trimmed = text.trim();
      const retrievalOff = modeFromSettings(settings) === 'off';
      const allowsNoRetrieval =
        state.health?.variant === 'B0' || state.health?.variant === 'B1';
      if (!trimmed || (retrievalOff && !allowsNoRetrieval)) return;

      const conversationId = state.activeId;
      if (!conversationId) return;

      const now = Date.now();
      const userMessage: Message = {
        id: newId(),
        role: 'user',
        text: trimmed,
        createdAt: now,
      };
      const assistantId = newId();
      const assistantMessage: Message = {
        id: assistantId,
        role: 'assistant',
        text: '',
        createdAt: now + 1,
        pending: true,
        settings: { ...settings },
      };

      setState((prev) => ({
        ...prev,
        conversations: prev.conversations.map((conversation) =>
          conversation.id !== conversationId
            ? conversation
            : {
                ...conversation,
                title:
                  conversation.messages.length === 0 && conversation.title === 'Chat baru'
                    ? titleFromText(trimmed)
                    : conversation.title,
                updatedAt: now,
                messages: [...conversation.messages, userMessage, assistantMessage],
              },
        ),
      }));

      const replaceAssistant = (answer: {
        text: string;
        citations: Citation[];
        toolCalls?: Message['toolCalls'];
        authorization?: Message['authorization'];
        temporal?: Message['temporal'];
        verification?: Message['verification'];
        error?: boolean;
        traceId?: string;
      }) => {
        setState((prev) => ({
          ...prev,
          conversations: prev.conversations.map((conversation) =>
            conversation.id !== conversationId
              ? conversation
              : {
                  ...conversation,
                  updatedAt: Date.now(),
                  messages: conversation.messages.map((message) =>
                    message.id !== assistantId
                      ? message
                      : {
                          ...message,
                          pending: false,
                          text: answer.text,
                          citations: answer.citations,
                          toolCalls: answer.toolCalls,
                          authorization: answer.authorization,
                          temporal: answer.temporal,
                          verification: answer.verification,
                          error: answer.error,
                          traceId: answer.traceId,
                        },
                  ),
                },
          ),
        }));
      };

      try {
        const answer = await askApi(trimmed, settings, {
          includeTrace: settings.traceEnabled !== false,
        });
        if (answer.trace) onTrace?.(assistantId, answer.trace);
        replaceAssistant({
          text: answer.text,
          citations: answer.citations,
          toolCalls: answer.toolCalls,
          authorization: answer.authorization,
          temporal: answer.temporal,
          verification: answer.verification,
          traceId: answer.trace?.trace_id,
        });
      } catch (error) {
        console.error('PokeRAG API tidak tersedia.', error);
        replaceAssistant({
          text: 'Backend tidak merespons. Periksa /api/health lalu coba lagi.',
          citations: [],
          error: true,
        });
      }
    },
    [state.activeId, state.health?.variant],
  );

  return {
    state,
    health: state.health ?? null,
    healthError,
    newChat,
    selectChat,
    deleteChat,
    updateSettings,
    send,
  };
}

export type ChatStore = ReturnType<typeof useChatStore>;
