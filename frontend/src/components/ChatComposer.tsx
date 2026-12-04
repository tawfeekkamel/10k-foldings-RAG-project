import { useEffect, useRef } from 'react';
import { ArrowUp, Cpu, Square } from 'lucide-react';
import type { RagConfig } from '../types/rag';

interface ChatComposerProps {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  isStreaming: boolean;
  config: RagConfig;
  onOpenConfig: () => void;
}

export function ChatComposer({
  value,
  onChange,
  onSubmit,
  onStop,
  isStreaming,
  config,
  onOpenConfig,
}: ChatComposerProps) {
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [value]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (!isStreaming && value.trim()) {
        onSubmit();
      }
    }
  };

  const shortModel = config.model_name.includes('/')
    ? config.model_name.split('/').pop()
    : config.model_name;

  return (
    <div className="composer-dock">
      <div className="composer-box">
        <textarea
          ref={textareaRef}
          className="composer-textarea"
          rows={1}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask about revenue, capital ratios, risk factors, or compare 10-K filings…"
          disabled={isStreaming}
          aria-label="Ask a financial question"
        />

        <div className="composer-toolbar">
          <button
            type="button"
            className="model-chip"
            onClick={onOpenConfig}
            title="Change model or retrieval parameters"
          >
            <Cpu size={12} />
            <span>
              {config.llm_provider} · {shortModel}
            </span>
          </button>

          <div className="composer-actions">
            <span className="composer-hint">Enter to send · Shift+Enter for newline</span>
            {isStreaming ? (
              <button
                type="button"
                className="stop-btn"
                onClick={onStop}
                title="Stop generating"
              >
                <Square size={12} fill="currentColor" />
                <span>Stop</span>
              </button>
            ) : (
              <button
                type="button"
                className="send-btn"
                onClick={onSubmit}
                disabled={!value.trim()}
                title="Send message"
                aria-label="Send message"
              >
                <ArrowUp size={16} strokeWidth={2.2} />
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
