import { ArrowUpRight, FileSpreadsheet } from 'lucide-react';
import type { StatusResponse } from '../types/rag';

interface ExamplePrompt {
  category: string;
  question: string;
}

const EXAMPLE_PROMPTS: ExamplePrompt[] = [
  {
    category: 'Single-Fact',
    question:
      'What primary market risks does Apple disclose under Item 7A of its FY2025 Form 10-K?',
  },
  {
    category: 'Numerical',
    question:
      'Compare Apple and Microsoft FY2025 total revenue, operating income, and net income.',
  },
  {
    category: 'Analytical',
    question:
      'How is Microsoft describing the financial and capital expenditure impact of AI infrastructure investments in FY2025?',
  },
  {
    category: 'Comparative',
    question:
      'Compare the Common Equity Tier 1 (CET1) capital ratios and capital adequacy disclosures of JPMorgan Chase and Bank of America.',
  },
];

interface EmptyStateProps {
  status: StatusResponse | null;
  onSelectPrompt: (question: string) => void;
}

export function EmptyState({ status, onSelectPrompt }: EmptyStateProps) {
  const companies = status ? Object.keys(status.companies).sort() : [];

  return (
    <section className="empty-state" aria-label="Welcome">
      <div className="empty-header">
        <span className="empty-kicker">
          <FileSpreadsheet size={13} />
          <span>Agentic SEC 10-K Research</span>
        </span>
        <h1 className="empty-title">Ask across indexed annual filings.</h1>
        <p className="empty-subtitle">
          {companies.length > 0
            ? `Hybrid semantic + BM25 retrieval with neural reranking across ${companies.join(', ')}.`
            : 'Hybrid semantic + BM25 retrieval with neural reranking and grounded section-level citations.'}
        </p>
      </div>

      <div className="examples-grid">
        {EXAMPLE_PROMPTS.map((item) => (
          <button
            key={item.category}
            type="button"
            className="example-card"
            onClick={() => onSelectPrompt(item.question)}
          >
            <span className="example-tag">
              <span>{item.category}</span>
              <ArrowUpRight size={12} />
            </span>
            <span className="example-question">{item.question}</span>
          </button>
        ))}
      </div>
    </section>
  );
}
