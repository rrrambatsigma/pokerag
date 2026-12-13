import type { Mode, Settings, Variant } from '../types';

export const VARIANTS: { value: Variant; label: string; detail: string }[] = [
  { value: 'B0', label: 'B0', detail: 'Model polos, tanpa retrieval.' },
  { value: 'B1', label: 'B1', detail: 'Prompt terstruktur dan abstain, tanpa retrieval.' },
  { value: 'B2', label: 'B2', detail: 'Dense retrieval, fixed chunk, top-5.' },
  { value: 'B3', label: 'B3', detail: 'Hybrid retrieval dan reranker.' },
  { value: 'B4', label: 'B4', detail: 'B3 + planner, sufficiency, verifier.' },
];

export function variantDetail(variant: Variant): string {
  return VARIANTS.find((item) => item.value === variant)?.detail ?? '';
}

export function variantMode(variant: Variant): Mode {
  if (variant === 'B0' || variant === 'B1') return 'off';
  if (variant === 'B2') return 'dense';
  return 'hybrid';
}

export function modeFromSettings(settings: Settings): Mode {
  if (settings.dense && settings.bm25) return 'hybrid';
  if (settings.dense) return 'dense';
  if (settings.bm25) return 'bm25';
  return 'off';
}

export const MODE_LABEL: Record<Mode, string> = {
  hybrid: 'HYBRID',
  dense: 'DENSE',
  bm25: 'BM25',
  off: 'TANPA RETRIEVAL',
};

export function strategyLabel(strategy: Settings['strategy']): string {
  return strategy.toUpperCase();
}
