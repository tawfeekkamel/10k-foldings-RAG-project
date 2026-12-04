import { useState } from 'react';
import { BookMarked, ChevronDown, ChevronRight } from 'lucide-react';
import type { SourceCitation } from '../types/rag';

interface SourcesDrawerProps {
  sources: SourceCitation[];
}

export function SourcesDrawer({ sources }: SourcesDrawerProps) {
  const [open, setOpen] = useState(false);
  const [expandedCards, setExpandedCards] = useState<Record<number, boolean>>({});

  if (!sources.length) return null;

  const uniqueCompanies = Array.from(
    new Set(sources.map((s) => s.company).filter(Boolean))
  );

  const toggleCard = (idx: number) => {
    setExpandedCards((prev) => ({ ...prev, [idx]: !prev[idx] }));
  };

  return (
    <div className="sources-drawer">
      <button
        type="button"
        className="sources-toggle"
        onClick={() => setOpen((prev) => !prev)}
        aria-expanded={open}
      >
        <span className="sources-toggle-left">
          <BookMarked size={14} style={{ color: 'var(--accent-text)' }} />
          <span className="sources-label">
            {sources.length} {sources.length === 1 ? 'Source' : 'Sources'} & Citations
          </span>
          {uniqueCompanies.map((company) => (
            <span key={company} className="company-chip">
              {company}
            </span>
          ))}
        </span>
        {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
      </button>

      {open && (
        <div className="sources-list">
          {sources.map((source, idx) => {
            const isLong = source.content.length > 360 || source.content.split('\n').length > 6;
            const isExpanded = Boolean(expandedCards[idx]);

            return (
              <article key={`${source.company}-${idx}`} className="citation-card">
                <div className="citation-meta">
                  <span className="citation-index">[{idx + 1}]</span>
                  <span className="citation-company">{source.company}</span>
                  {source.year && source.year !== 'Unknown' && (
                    <span className="citation-year">FY{source.year}</span>
                  )}
                  {source.context && source.context !== 'Unknown' && (
                    <span className="citation-section" title={source.context}>
                      {source.context}
                    </span>
                  )}
                </div>

                <div className={`citation-content ${isExpanded ? 'expanded' : ''}`}>
                  {source.content}
                </div>

                {isLong && (
                  <button
                    type="button"
                    className="citation-expand-btn"
                    onClick={() => toggleCard(idx)}
                  >
                    {isExpanded ? 'Show less' : 'Show full excerpt'}
                  </button>
                )}
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
