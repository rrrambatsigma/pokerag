import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { TraceInspector } from '../../components/TraceInspector';
import { traceFixture } from './fixtures';

describe('trace inspector', () => {
  it('renders B4 stages and citations', () => {
    render(<TraceInspector trace={traceFixture()} warnings={[]} onImport={vi.fn()} />);
    expect(screen.getAllByText(/generation/).length).toBeGreaterThan(0);
    expect(screen.getByText(/Water\/Ice/)).toBeInTheDocument();
  });

  it('renders B6 tools and verification', () => {
    const trace = traceFixture({
      variant: 'B6',
      tool_calls: [{ tool: 'document_version', arguments: { doc_id: 'd1' }, authorized: true, ok: true, trigger: 'intent_repair' }],
      verification_attempts: [{ attempt_id: 'v1', attempt: 1, decision: 'accepted', model_call_id: 'gen-1' }],
    });
    render(<TraceInspector trace={trace} warnings={['trace ditandai tidak lengkap']} onImport={vi.fn()} />);
    expect(screen.getByText(/trace ditandai tidak lengkap/)).toBeInTheDocument();
    expect(screen.getByText(/Tools 1/)).toBeInTheDocument();
  });

  it('shows empty state without trace', () => {
    render(<TraceInspector trace={null} warnings={[]} onImport={vi.fn()} error={null} />);
    expect(screen.getByText(/belum ada trace/)).toBeInTheDocument();
  });
});
