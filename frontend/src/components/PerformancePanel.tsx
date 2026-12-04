import { Activity, Trash2 } from 'lucide-react';
import type { PerformanceRecord } from '../types/rag';

interface PerformancePanelProps {
  records: PerformanceRecord[];
  onClear: () => void;
}

export function PerformancePanel({ records, onClear }: PerformancePanelProps) {
  if (records.length === 0) {
    return (
      <div className="perf-empty">
        <Activity size={20} className="perf-empty-icon" />
        <p className="perf-empty-title">No session metrics yet</p>
        <p className="perf-empty-desc">
          Run a question in chat to track retrieval latency, LLM generation time, tool calls, and
          throughput in real time.
        </p>
      </div>
    );
  }

  const count = records.length;
  const avgTotal = records.reduce((s, r) => s + r.total_s, 0) / count;
  const avgRetrieve = records.reduce((s, r) => s + r.retrieve_s, 0) / count;
  const avgGenerate = records.reduce((s, r) => s + r.generate_s, 0) / count;
  const avgSearches = records.reduce((s, r) => s + r.searches, 0) / count;

  const latest = records[records.length - 1];
  const retPct = latest.total_s > 0 ? Math.min(100, (latest.retrieve_s / latest.total_s) * 100) : 0;
  const genPct = Math.max(0, 100 - retPct);
  const latestTokPerSec =
    latest.generate_s > 0 ? latest.est_tokens / latest.generate_s : 0;

  return (
    <div className="perf-panel">
      <div className="perf-section-header">
        <div>
          <h3 className="perf-heading">Session Summary</h3>
          <p className="perf-subtext">
            {count} {count === 1 ? 'query' : 'queries'} measured in this session
          </p>
        </div>
        <button
          type="button"
          className="icon-btn"
          onClick={onClear}
          title="Clear session performance history"
        >
          <Trash2 size={13} />
          <span>Clear</span>
        </button>
      </div>

      <div className="perf-kpi-grid">
        <div className="perf-kpi-card">
          <span className="perf-kpi-label">Avg Total</span>
          <span className="perf-kpi-value">{avgTotal.toFixed(2)}s</span>
          <span className="perf-kpi-meta">Latest {latest.total_s.toFixed(2)}s</span>
        </div>
        <div className="perf-kpi-card">
          <span className="perf-kpi-label">Avg Retrieve</span>
          <span className="perf-kpi-value">{avgRetrieve.toFixed(2)}s</span>
          <span className="perf-kpi-meta">Latest {latest.retrieve_s.toFixed(2)}s</span>
        </div>
        <div className="perf-kpi-card">
          <span className="perf-kpi-label">Avg Generation</span>
          <span className="perf-kpi-value">{avgGenerate.toFixed(2)}s</span>
          <span className="perf-kpi-meta">
            ~{latestTokPerSec.toFixed(1)} tok/s
          </span>
        </div>
        <div className="perf-kpi-card">
          <span className="perf-kpi-label">Avg Searches</span>
          <span className="perf-kpi-value">{avgSearches.toFixed(1)}</span>
          <span className="perf-kpi-meta">{latest.sources} sources last</span>
        </div>
      </div>

      <div className="perf-breakdown-card">
        <div className="perf-breakdown-head">
          <span className="perf-kpi-label">Latest Query Breakdown</span>
          <span className="perf-mono">{latest.total_s.toFixed(2)}s</span>
        </div>
        <div className="perf-split-bar" role="img" aria-label="Retrieval versus generation latency split">
          <div className="perf-split-ret" style={{ width: `${retPct}%` }} />
          <div className="perf-split-gen" style={{ width: `${genPct}%` }} />
        </div>
        <div className="perf-legend">
          <span>
            <i className="perf-dot ret" />
            Retrieve {latest.retrieve_s.toFixed(2)}s ({retPct.toFixed(0)}%)
          </span>
          <span>
            <i className="perf-dot gen" />
            LLM Gen {latest.generate_s.toFixed(2)}s ({genPct.toFixed(0)}%)
          </span>
        </div>
      </div>

      <div className="perf-log-section">
        <h3 className="perf-heading">Query History</h3>
        <div className="perf-log-list">
          {[...records].reverse().map((r, idx) => (
            <div key={r.id} className="perf-log-item">
              <div className="perf-log-top">
                <span className="perf-log-num">Q{count - idx}</span>
                <span className="perf-log-query" title={r.query}>
                  {r.query}
                </span>
              </div>
              <div className="perf-log-meta">
                <span className="perf-model-tag">
                  {r.provider} · {r.model.split('/').pop()}
                </span>
                <span className="perf-mono">
                  ret {r.retrieve_s.toFixed(2)}s · gen {r.generate_s.toFixed(2)}s · tot{' '}
                  {r.total_s.toFixed(2)}s
                </span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
