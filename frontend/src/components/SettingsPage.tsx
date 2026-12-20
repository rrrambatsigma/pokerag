import { MODE_LABEL, VARIANTTS, modeFromSettings, variantDetail, variantMode } from '../lib/mode';
import { SNAPSHOT } from '../mock/data';
import type {
  Generation,
  HealthInfo,
  MetadataFilter,
  PokemonType,
  Settings,
  Strategy,
} from '../types';
import { PixelButton, PixelChip, PixelStepper, PixelSwitch } from './ui';

interface SettingsPageProps {
  settings: Settings;
  health?: HealthInfo | null;
  effectiveVariant?: string;
  onChange: (patch: Partial<Settings>) => void;
}

const STRATEGYES: { value: Strategy; label: string }[] = [
  { value: 'fixed', label: 'FIXED' },
  { value: 'heading', label: 'HEADING' },
  { value: 'hierarchical', label: 'HIERARCHICAL' },
];

const TYPES: PokemonType[] = [
  'normal',
  'fire',
  'water',
  'electric',
  'grass',
  'ice',
  'fighting',
  'poison',
  'ground',
  'flying',
  'psychic',
  'bug',
  'rock',
  'ghost',
  'dragon',
  'dark',
  'steel',
  'fairy',
];

const GENERATIONS: { value: Generation; label: string }[] = [
  { value: 1, label: 'GEN I' },
  { value: 2, label: 'GEN II' },
  { value: 3, label: 'GEN III' },
];

export function SettingsPage({ settings, health, effectiveVariant, onChange }: SettingsPageProps) {
  const mode = modeFromSettings(settings);
  const filter = settings.filter;
  const filterEnabled = health?.filter ?? true;
  const locked = Boolean(health);
  const pinned = Boolean(health?.pinned);
  const variant = effectiveVariant ?? settings.variant;
  const effectiveMode = locked ? variantMode(variant) : mode;
  const selectable = new Set(health?.selectable_variants ?? VARIANTTS.map((item) => item.value));
  const variants = VARIANTTS.filter((item) => selectable.has(item.value));

  const setFilter = (patch: Partial<MetadataFilter>) => {
    const base: MetadataFilter = filter ?? { types: [], typeMode: 'any' };
    const next: MetadataFilter = { ...base, ...patch };
    const empty = next.types.length === 0 && !next.generation;
    onChange({ filter: empty ? undefined : next });
  };

  const toggleType = (type: PokemonType) => {
    const selected = filter?.types ?? [];
    const types = selected.includes(type)
      ? selected.filter((item) => item !== type)
      : [...selected, type];
    setFilter({ types });
  };

  const resetFilter = () => onChange({ filter: undefined });

  return (
    <div className="win settings-shell">
      <div className="win-title">
        <span>SETTINGS</span>
        <span />
      </div>

      <div className="settings">
        <div className="card blue">
          <h3>EXPERIMENT MODE</h3>
          <div className="body">
            {pinned ? (
              <p className="sub">
                Server-pinned variant: <b>{variant}</b>. Variant switching is disabled.
              </p>
            ) : (
              <div className="chips" role="group" aria-label="Varian eksperimen">
                {variants.map((item) => (
                  <PixelChip
                    key={item.value}
                    active={settings.variant === item.value}
                    onClick={() => onChange({ variant: item.value })}
                  >
                    {item.label}
                  </PixelChip>
                ))}
              </div>
            )}
            <div className="readout">
              <span>VARIANT</span>
              <b>{variant}</b>
            </div>
            <p className="sub" style={{ margin: '8px 0 0' }}>
              {variantDetail(variant)}
            </p>
            <p className="warn" style={{ marginTop: 8 }}>
              Retrieval, chunking and top-k follow the variant preset.
            </p>
            {(variant === 'B5' || variant === 'B6') && (
              <p className="sub" style={{ marginTop: 8 }}>
                PEFT adapter: {health?.adapters_available?.[variant] ? 'available on disk' : 'not available on disk'} ·{' '}
                {health?.adapters_loaded?.includes(variant) ? 'loaded' : 'not loaded'}.
              </p>
            )}
            <div className="row">
              <span>
                Record trace
                <span className="sub">stored in memory, not localStorage</span>
              </span>
              <PixelSwitch
                checked={settings.traceEnabled !== false}
                label="Record trace eksekusi"
                onChange={(traceEnabled) => onChange({ traceEnabled })}
              />
            </div>
          </div>
        </div>

        <div className="card blue">
          <h3>SEARCH</h3>
          <div className="body">
            {locked ? (
              <>
                <div className="readout">
                  <span>MODE</span>
                  <b>{effectiveMode === 'off' ? 'NO RETRIEVAL' : MODE_LABEL[effectiveMode]}</b>
                </div>
                <p className="sub">
                  Mode dan strategi mengikuti ladder varian resmi. Kontrol manual hanya
                  tersedia pada mode stub tanpa backend.
                </p>
              </>
            ) : (
              <>
            <div className="row">
              <span>
                Makna teks
                <span className="sub">dense · Qdrant</span>
              </span>
              <PixelSwitch
                checked={settings.dense}
                label="Semantic search"
                onChange={(dense) => onChange({ dense })}
              />
            </div>
            <div className="row">
              <span>
                Kata kunci
                <span className="sub">BM25</span>
              </span>
              <PixelSwitch
                checked={settings.bm25}
                label="Keyword search"
                onChange={(bm25) => onChange({ bm25 })}
              />
            </div>
            <div className="readout">
              <span>MODE</span>
              <b>{MODE_LABEL[mode]}</b>
            </div>
            {mode === 'off' && <div className="warn">Select at least one.</div>}
              </>
            )}
          </div>
        </div>

        <div className="card green">
          <h3>CHUNKING</h3>
          <div className="body">
            {locked ? (
              <>
                <div className="readout">
                  <span>STRATEGY</span>
                  <b>{health?.strategy?.toUpperCase() ?? 'HEADING'}</b>
                </div>
                <p className="sub">
                  Chunking and evidence budget follow the variant preset.
                </p>
              </>
            ) : (
              <>
                <div className="chips" role="group" aria-label="Strategi chunking">
                  {STRATEGYES.map((strategy) => (
                    <PixelChip
                      key={strategy.value}
                      active={settings.strategy === strategy.value}
                      onClick={() => onChange({ strategy: strategy.value })}
                    >
                      {strategy.label}
                    </PixelChip>
                  ))}
                </div>
                <div className="row">
                  <span>Evidence budget</span>
                  <PixelStepper
                    value={settings.topK}
                    label="Evidence budget"
                    onChange={(topK) => onChange({ topK })}
                  />
                </div>
              </>
            )}
          </div>
        </div>

        {filterEnabled && (
          <div className="card orange">
            <h3>FILTER METADATA</h3>
            <div className="body">
              <div className="sub">B3-B6: matching results only</div>
              <div className="chips filter-types" role="group" aria-label="Filter tipe">
                {TYPES.map((type) => (
                  <PixelChip
                    key={type}
                    active={filter?.types.includes(type) ?? false}
                    onClick={() => toggleType(type)}
                  >
                    {type.toUpperCase()}
                  </PixelChip>
                ))}
              </div>
              <div className="row">
                <span>Mode tipe</span>
                <div className="chips" role="group" aria-label="Mode filter tipe">
                  <PixelChip
                    active={(filter?.typeMode ?? 'any') === 'any'}
                    onClick={() => setFilter({ typeMode: 'any' })}
                  >
                    ANY
                  </PixelChip>
                  <PixelChip
                    active={filter?.typeMode === 'all'}
                    onClick={() => setFilter({ typeMode: 'all' })}
                  >
                    ALL
                  </PixelChip>
                </div>
              </div>
              <div className="row">
                <span>Generation</span>
                <div className="chips" role="group" aria-label="Filter generasi">
                  {GENERATIONS.map((generation) => (
                    <PixelChip
                      key={generation.value}
                      active={filter?.generation === generation.value}
                      onClick={() =>
                        setFilter({
                          generation:
                            filter?.generation === generation.value
                              ? undefined
                              : generation.value,
                        })
                      }
                    >
                      {generation.label}
                    </PixelChip>
                  ))}
                </div>
              </div>
              <PixelButton variant="blue" full onClick={resetFilter}>
                RESET FILTER
              </PixelButton>
            </div>
          </div>
        )}

        <div className="card dark">
          <h3>DATA</h3>
          <div className="body">
            <div className="kv">
              <span>Collection</span>
              <span>{SNAPSHOT.docs} Pokémon · Gen I–III</span>
              <span>Model</span>
              <span>{SNAPSHOT.model}</span>
              <span>Index</span>
              <span>{SNAPSHOT.indexVersion}</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
