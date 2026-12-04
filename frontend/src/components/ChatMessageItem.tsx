import { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { AlertCircle, Check, Copy } from 'lucide-react';
import type { ChatMessage } from '../types/rag';
import { AgentActivity } from './AgentActivity';
import { ThinkingDropdown } from './ThinkingDropdown';
import { SourcesDrawer } from './SourcesDrawer';

interface ChatMessageItemProps {
  message: ChatMessage;
}

export function ChatMessageItem({ message }: ChatMessageItemProps) {
  const [copied, setCopied] = useState(false);

  if (message.role === 'user') {
    return (
      <div className="message-row user">
        <div className="user-bubble">{message.content}</div>
      </div>
    );
  }

  const handleCopy = async () => {
    if (!message.content) return;
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard API may be unavailable in insecure contexts
    }
  };

  const hasSteps = Boolean(message.steps && message.steps.length > 0);
  const hasThinking = Boolean(message.thinking && message.thinking.trim().length > 0);
  const isActivelyThinking = Boolean(
    message.isStreaming && hasThinking && !message.content
  );
  const showThinkingPlaceholder =
    message.isStreaming && !message.content && !hasSteps && !hasThinking && !message.error;

  return (
    <div className="message-row assistant">
      <div className="assistant-block">
        {hasThinking && (
          <ThinkingDropdown
            thinking={message.thinking!}
            isActivelyThinking={isActivelyThinking}
          />
        )}

        {hasSteps && (
          <AgentActivity steps={message.steps!} isStreaming={message.isStreaming} />
        )}

        {showThinkingPlaceholder && (
          <div className="thinking-line" aria-live="polite">
            <span className="pulse-dot" />
            <span>Analyzing question and planning filing search…</span>
          </div>
        )}

        {message.content && (
          <div className="prose">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>
          </div>
        )}

        {message.error && (
          <div className="error-banner" role="alert">
            <AlertCircle size={15} style={{ flexShrink: 0 }} />
            <span>{message.error}</span>
          </div>
        )}

        {!message.isStreaming && (message.metadata || message.content) && (
          <div className="message-footer">
            {message.metadata ? (
              <div className="latency-pill" title="Retrieval time · Total time · Tool calls">
                <span>retrieve {message.metadata.retrieve_s.toFixed(2)}s</span>
                <span className="latency-sep">·</span>
                <span>total {message.metadata.total_s.toFixed(2)}s</span>
                <span className="latency-sep">·</span>
                <span>
                  {message.metadata.tool_calls.length}{' '}
                  {message.metadata.tool_calls.length === 1 ? 'search' : 'searches'}
                </span>
              </div>
            ) : (
              <span />
            )}

            {message.content && (
              <button
                type="button"
                className="copy-btn"
                onClick={handleCopy}
                title="Copy Markdown answer"
              >
                {copied ? <Check size={13} /> : <Copy size={13} />}
                <span>{copied ? 'Copied' : 'Copy'}</span>
              </button>
            )}
          </div>
        )}

        {!message.isStreaming &&
          message.metadata &&
          message.metadata.sources.length > 0 && (
            <SourcesDrawer sources={message.metadata.sources} />
          )}
      </div>
    </div>
  );
}
