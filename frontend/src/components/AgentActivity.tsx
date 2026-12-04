import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Loader2,
  Search,
  XCircle,
} from 'lucide-react';
import type { AgentStep } from '../types/rag';

interface AgentActivityProps {
  steps: AgentStep[];
  isStreaming?: boolean;
}

export function AgentActivity({ steps, isStreaming = false }: AgentActivityProps) {
  const [expanded, setExpanded] = useState(isStreaming);

  // Auto-collapse gently once streaming finishes and answer is ready, while still allowing manual toggle
  useEffect(() => {
    if (!isStreaming) {
      setExpanded(false);
    }
  }, [isStreaming]);

  if (!steps.length) return null;

  const activeStep = steps.find((s) => s.status === 'searching');
  const companies = Array.from(
    new Set(steps.map((s) => s.company).filter((c): c is string => Boolean(c)))
  );
  const completedCount = steps.filter((s) => s.status === 'completed').length;

  let summaryText = '';
  if (activeStep) {
    summaryText = activeStep.company
      ? `Searching ${activeStep.company} 10-K: "${activeStep.query}"`
      : `Searching filings: "${activeStep.query}"`;
  } else if (companies.length > 0) {
    summaryText = `Searched ${completedCount || steps.length} ${
      (completedCount || steps.length) === 1 ? 'query' : 'queries'
    } · ${companies.join(', ')}`;
  } else {
    summaryText = `Executed ${steps.length} retrieval ${steps.length === 1 ? 'step' : 'steps'}`;
  }

  return (
    <div className="activity-card">
      <button
        type="button"
        className="activity-toggle"
        onClick={() => setExpanded((prev) => !prev)}
        aria-expanded={expanded}
      >
        <span className="activity-toggle-left">
          {activeStep ? (
            <Loader2 size={14} className="step-icon searching" />
          ) : (
            <Search size={13} style={{ color: 'var(--accent-text)', flexShrink: 0 }} />
          )}
          <span className="activity-summary-text">{summaryText}</span>
        </span>
        {expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
      </button>

      {expanded && (
        <div className="activity-steps">
          {steps.map((step) => (
            <div key={step.id} className="activity-step">
              {step.status === 'searching' && (
                <Loader2 size={14} className="step-icon searching" />
              )}
              {step.status === 'completed' && (
                <CheckCircle2 size={14} className="step-icon completed" />
              )}
              {step.status === 'failed' && (
                <XCircle size={14} className="step-icon failed" />
              )}
              {step.status === 'warning' && (
                <AlertTriangle size={14} className="step-icon warning" />
              )}

              <div className="step-body">
                {step.company && (
                  <span className="step-company-badge">{step.company}</span>
                )}
                <span className="step-query">{step.query}</span>
                {step.detail && <span className="step-detail">— {step.detail}</span>}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
