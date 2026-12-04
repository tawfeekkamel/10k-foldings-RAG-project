import { useState, type KeyboardEvent } from 'react';
import {
  Check,
  MessageSquare,
  Pencil,
  Plus,
  Trash2,
  X,
} from 'lucide-react';
import type { ConversationSummary } from '../types/rag';

interface ChatSidebarProps {
  open: boolean;
  conversations: ConversationSummary[];
  activeId: string | null;
  loading: boolean;
  onSelect: (id: string) => void;
  onNewChat: () => void;
  onRename: (id: string, title: string) => Promise<void>;
  onDelete: (id: string) => Promise<void>;
  onClose: () => void;
}

function formatRelativeTime(timestampMs: number): string {
  const diffSec = Math.max(0, Math.floor((Date.now() - timestampMs) / 1000));
  if (diffSec < 60) return 'Just now';
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  const diffDays = Math.floor(diffHr / 24);
  if (diffDays < 7) return `${diffDays}d ago`;
  return new Date(timestampMs).toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
  });
}

export function ChatSidebar({
  open,
  conversations,
  activeId,
  loading,
  onSelect,
  onNewChat,
  onRename,
  onDelete,
  onClose,
}: ChatSidebarProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editValue, setEditValue] = useState('');
  const [busyId, setBusyId] = useState<string | null>(null);

  const startEditing = (conv: ConversationSummary) => {
    setEditingId(conv.id);
    setEditValue(conv.title);
  };

  const cancelEditing = () => {
    setEditingId(null);
    setEditValue('');
  };

  const commitRename = async (id: string) => {
    const trimmed = editValue.trim();
    if (!trimmed) {
      cancelEditing();
      return;
    }
    setBusyId(id);
    try {
      await onRename(id, trimmed);
      setEditingId(null);
      setEditValue('');
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (id: string) => {
    setBusyId(id);
    try {
      await onDelete(id);
    } finally {
      setBusyId(null);
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLInputElement>, id: string) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      void commitRename(id);
    } else if (e.key === 'Escape') {
      e.preventDefault();
      cancelEditing();
    }
  };

  return (
    <>
      {open && (
        <div
          className="sidebar-backdrop"
          onClick={onClose}
          aria-hidden="true"
        />
      )}
      <aside
        className={`chat-sidebar ${open ? 'open' : 'closed'}`}
        aria-label="Chat history"
      >
        <div className="sidebar-header">
          <span className="sidebar-title">History</span>
          <button
            type="button"
            className="sidebar-new-btn"
            onClick={onNewChat}
            title="Start a new conversation"
          >
            <Plus size={14} />
            <span>New chat</span>
          </button>
        </div>

        <div className="sidebar-list">
          {loading && conversations.length === 0 ? (
            <div className="sidebar-empty">Loading conversations…</div>
          ) : conversations.length === 0 ? (
            <div className="sidebar-empty">
              <MessageSquare size={18} strokeWidth={1.7} />
              <p>No saved chats yet.</p>
              <span>Your conversations will appear here automatically.</span>
            </div>
          ) : (
            conversations.map((conv) => {
              const isActive = conv.id === activeId;
              const isEditing = editingId === conv.id;
              const isBusy = busyId === conv.id;

              return (
                <div
                  key={conv.id}
                  className={`sidebar-item ${isActive ? 'active' : ''}`}
                >
                  {isEditing ? (
                    <div className="sidebar-edit-row">
                      <input
                        type="text"
                        className="sidebar-edit-input"
                        value={editValue}
                        onChange={(e) => setEditValue(e.target.value)}
                        onKeyDown={(e) => handleKeyDown(e, conv.id)}
                        autoFocus
                        disabled={isBusy}
                        aria-label="Rename conversation"
                      />
                      <button
                        type="button"
                        className="sidebar-action-btn"
                        onClick={() => void commitRename(conv.id)}
                        disabled={isBusy}
                        title="Save title"
                      >
                        <Check size={13} />
                      </button>
                      <button
                        type="button"
                        className="sidebar-action-btn"
                        onClick={cancelEditing}
                        disabled={isBusy}
                        title="Cancel"
                      >
                        <X size={13} />
                      </button>
                    </div>
                  ) : (
                    <>
                      <button
                        type="button"
                        className="sidebar-item-main"
                        onClick={() => onSelect(conv.id)}
                        title={conv.title}
                      >
                        <span className="sidebar-item-title">{conv.title}</span>
                        <span className="sidebar-item-meta">
                          {formatRelativeTime(conv.updated_at)}
                          {conv.message_count > 0
                            ? ` · ${conv.message_count} msg${conv.message_count === 1 ? '' : 's'}`
                            : ''}
                        </span>
                      </button>

                      <div className="sidebar-item-actions">
                        <button
                          type="button"
                          className="sidebar-action-btn"
                          onClick={(e) => {
                            e.stopPropagation();
                            startEditing(conv);
                          }}
                          disabled={isBusy}
                          title="Rename conversation"
                          aria-label={`Rename ${conv.title}`}
                        >
                          <Pencil size={13} />
                        </button>
                        <button
                          type="button"
                          className="sidebar-action-btn danger"
                          onClick={(e) => {
                            e.stopPropagation();
                            void handleDelete(conv.id);
                          }}
                          disabled={isBusy}
                          title="Delete conversation"
                          aria-label={`Delete ${conv.title}`}
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </>
                  )}
                </div>
              );
            })
          )}
        </div>
      </aside>
    </>
  );
}
