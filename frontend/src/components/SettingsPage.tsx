import { VARIANTS, variantDetail } from '../lib/mode';
import { SNAPSHOT } from '../mock/data';
import type { Settings } from '../types';
import { PixelChip } from './ui';

interface SettingsPageProps {
  settings: Settings;
  onChange: (patch: Partial<Settings>) => void;
}

export function SettingsPage({ settings, onChange }: SettingsPageProps) {
  return (
    <div className="win settings-shell">
      <div className="win-title">
        <span>SETELAN</span>
        <span />
      </div>

      <div className="settings">
        <div className="card blue">
          <h3>MODE EKSPERIMEN</h3>
          <div className="body">
            <div className="chips" role="group" aria-label="Varian eksperimen">
              {VARIANTS.map((variant) => (
                <PixelChip
                  key={variant.value}
                  active={settings.variant === variant.value}
                  onClick={() => onChange({ variant: variant.value })}
                >
                  {variant.label}
                </PixelChip>
              ))}
            </div>
            <div className="readout">
              <span>VARIAN</span>
              <b>{settings.variant}</b>
            </div>
            <p className="sub" style={{ margin: '8px 0 0' }}>
              {variantDetail(settings.variant)}
            </p>
            <p className="warn" style={{ marginTop: 8 }}>
              Retrieval, chunking, dan top-K mengikuti preset varian ini.
            </p>
          </div>
        </div>

        <div className="card dark">
          <h3>DATA</h3>
          <div className="body">
            <div className="kv">
              <span>Koleksi</span>
              <span>{SNAPSHOT.docs} Pokémon · Gen I–III</span>
              <span>Model</span>
              <span>{SNAPSHOT.model}</span>
              <span>Indeks</span>
              <span>{SNAPSHOT.indexVersion}</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
