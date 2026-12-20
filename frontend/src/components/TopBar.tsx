import { MODE_LABEL } from '../lib/mode';
import type { Mode, Tab } from '../types';

interface TopBarProps {
  mode: Mode;
  docs: number;
  tab: Tab;
  variant?: string;
  onTab: (tab: Tab) => void;
  onOpenHistory: () => void;
}

export function TopBar({
  mode,
  docs,
  tab,
  variant,
  onTab,
  onOpenHistory,
}: TopBarProps) {
  return (
    <header className="topbar">
      <div className="brand">
        <span className="glyph" aria-hidden="true" />
        POKéRAG
      </div>

      <div className="tabs" role="tablist" aria-label="Application sections">
        {([
          ['chat', 'CHAT'],
          ['inspector', 'INSPECTOR'],
          ['compare', 'COMPARE'],
          ['settings', 'SETTINGS'],
        ] as const).map(([value, label]) => (
          <button
            key={value}
            type="button"
            role="tab"
            aria-selected={tab === value}
            className={`tab ${tab === value ? 'active' : ''}`.trim()}
            onClick={() => onTab(value)}
          >
            {label}
          </button>
        ))}
      </div>

      {tab === 'chat' && (
        <button type="button" className="btn blue only-mobile" onClick={onOpenHistory}>
          HISTORY
        </button>
      )}

      <div className="spacer" />

      {variant && <div className="pill variant">{variant}</div>}
      <div className={`pill ${mode}`}>{MODE_LABEL[mode]}</div>
      <div className="pill plain">{docs} POKéMON</div>
    </header>
  );
}
