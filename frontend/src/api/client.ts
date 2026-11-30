import type {
  Citation,
  HealthInfo,
  Message,
  Settings,
  TemporalCheck,
  ToolCallTrace,
  VerificationReport,
} from '../types';

interface ChatPayload {
  message: Message;
}

export interface AssistantAnswer {
  text: string;
  citations: Citation[];
  toolCalls: ToolCallTrace[];
  authorization?: Record<string, number | boolean>;
  temporal?: TemporalCheck;
  verification?: VerificationReport;
}

/** Read the active ladder variant and its capabilities. */
export async function getHealth(): Promise<HealthInfo> {
  const response = await fetch('/api/health');
  if (!response.ok) {
    throw new Error(`API ${response.status}`);
  }
  return (await response.json()) as HealthInfo;
}

/** Send one question to the FastAPI backend through the Vite proxy. */
export async function askApi(
  text: string,
  settings: Settings,
): Promise<AssistantAnswer> {
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message: text, settings }),
  });

  if (!response.ok) {
    throw new Error(`API ${response.status}`);
  }

  const payload = (await response.json()) as ChatPayload;
  return {
    text: payload.message.text,
    citations: payload.message.citations ?? [],
    toolCalls: payload.message.toolCalls ?? [],
    authorization: payload.message.authorization,
    temporal: payload.message.temporal,
    verification: payload.message.verification,
  };
}
