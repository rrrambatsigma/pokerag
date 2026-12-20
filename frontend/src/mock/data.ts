import type { Settings } from '../types';

export const SNAPSHOT = {
  name: 'pokerag-corpus-v2',
  docs: 386,
  indexVersion: 'fa5a8dafad1e',
  model: 'bge-m3',
  dimension: 1024,
} as const;

export const DEFAULT_SETTINGS: Settings = {
  variant: 'B4',
  dense: true,
  bm25: true,
  strategy: 'heading',
  topK: 5,
  traceEnabled: true,
};

export function wikiUrl(title: string): string {
  return `https://bulbapedia.bulbagarden.net/wiki/${encodeURIComponent(title.replaceAll(' ', '_'))}`;
}

export const SUGGESTIONS = [
  'What does Eevee evolve into?',
  'What type is Charizard?',
  'Do Golbat and Butterfree share the same Egg Group, and how do their types differ?',
];
