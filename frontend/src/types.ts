export type PokemonType =
  | 'normal'
  | 'fire'
  | 'water'
  | 'electric'
  | 'grass'
  | 'ice'
  | 'fighting'
  | 'poison'
  | 'ground'
  | 'flying'
  | 'psychic'
  | 'bug'
  | 'rock'
  | 'ghost'
  | 'dragon'
  | 'dark'
  | 'steel'
  | 'fairy';

export type Strategy = 'fixed' | 'heading' | 'hierarchical';

export type Mode = 'hybrid' | 'dense' | 'bm25' | 'off';

export type Tab = 'chat' | 'inspector' | 'compare' | 'settings';

export type Variant = 'B0' | 'B1' | 'B2' | 'B3' | 'B4' | 'B5' | 'B6';

export type LadderVariant = Variant;

export type Generation = 1 | 2 | 3;

export interface MetadataFilter {
  types: PokemonType[];
  typeMode: 'any' | 'all';
  generation?: Generation;
  heading?: string;
}

export interface ToolCallTrace {
  tool: string;
  arguments: Record<string, unknown>;
  trigger?: 'model' | 'temporal_repair' | 'intent_repair';
  authorized: boolean;
  ok: boolean;
  error?: string | null;
  message?: string | null;
  elapsed_ms?: number;
  data?: Record<string, unknown> | null;
}

export interface TemporalClaim {
  kind: string;
  value: string;
  text: string;
}

export interface TemporalCheck {
  status: 'not_applicable' | 'match' | 'mismatch' | 'unverified';
  claims?: TemporalClaim[];
  checked_against?: string[];
  reason?: string;
}

export interface VerificationReport {
  supported: boolean;
  temporal: TemporalCheck;
  tool_consistent: boolean;
  llm_supported: boolean;
  reason: string;
}

export interface HealthInfo {
  status: string;
  snapshot: string;
  index_version: string;
  strategy: string;
  collection: string;
  generator: string;
  variant: LadderVariant | 'stub' | string;
  modes: Mode[];
  tools: string[];
  temporal: boolean;
  filter: boolean;
  pinned?: boolean;
  engine?: boolean;
  selectable_variants?: string[];
  adapter_paths?: Record<string, string>;
  adapters_available?: Record<string, string>;
  adapters_loaded?: string[];
  effective?: Record<string, unknown> | null;
}

export interface Settings {
  variant: Variant;
  dense: boolean;
  bm25: boolean;
  strategy: Strategy;
  topK: number;
  filter?: MetadataFilter;
  traceEnabled?: boolean;
}

export interface Citation {
  n: number;
  chunkId: string;
  docId: string;
  title: string;
  dex: number;
  types: PokemonType[];
  headingPath: string[];
  excerpt: string;
  url: string;
  score: number;
}

export interface Message {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  createdAt: number;
  citations?: Citation[];
  toolCalls?: ToolCallTrace[];
  authorization?: Record<string, number | boolean>;
  temporal?: TemporalCheck;
  verification?: VerificationReport;
  /** Settings snapshot used for this answer, kept for experiment traceability. */
  settings?: Settings;
  pending?: boolean;
  error?: boolean;
  traceId?: string;
}

export interface Conversation {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: Message[];
}

export interface UiState {
  version: 1;
  conversations: Conversation[];
  activeId: string | null;
  settings: Settings;
  health?: HealthInfo | null;
}
