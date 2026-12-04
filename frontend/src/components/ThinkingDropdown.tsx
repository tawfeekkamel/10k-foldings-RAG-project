import { useEffect, useState } from 'react';
import { Brain, ChevronDown, ChevronRight } from 'lucide-react';

interface ThinkingDropdownProps {
  thinking: string;
  isActivelyThinking: boolean;
}

export function ThinkingDropdown({ thinking, isActivelyThinking }: ThinkingDropdownProps) {
  const [expanded, setExpanded] = useState(isActivelyThinking);
  const [userToggled, setUserToggled] = useState(false);

  useEffect(() => {
    if (!userToggled) {
      setExpanded(isActivelyThinking);
    }
  }, [isActivelyThinking, userToggled]);

  if (!thinking) return null;

  const handleToggle = () => {
    setUserToggled(true);
    setExpanded((prev) => !prev);
  };

  return (
    <div className="thinking-card">
      <button
        type="button"
        className="thinking-toggle"
        onClick={handleToggle}
        aria-expanded={expanded}
      >
        <span className="thinking-toggle-left">
          {isActivelyThinking ? (
            <span className="pulse-dot" />
          ) : (
            <Brain size={14} className="thinking-icon" />
          )}
          <span className="thinking-label">
            {isActivelyThinking ? 'Thinking…' : 'Thought process'}
          </span>
        </span>
        {expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
      </button>

      {expanded && (
        <div className="thinking-body">
          <pre className="thinking-text">{thinking}</pre>
        </div>
      )}
    </div>
  );
}
