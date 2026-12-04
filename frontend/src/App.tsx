import { useCallback, useEffect, useRef, useState } from 'react';
import {
  checkHealth,
  createConversation,
  deleteConversation,
  getConversation,
  getStatus,
  listConversations,
  renameConversation,
  streamChat,
} from './api/client';
import { ChatComposer } from './components/ChatComposer';
import { ChatMessageItem } from './components/ChatMessageItem';
import { ChatSidebar } from './components/ChatSidebar';
import { EmptyState } from './components/EmptyState';
import { Header } from './components/Header';
import { SlideOverDrawer } from './components/SlideOverDrawer';
import {
  DEFAULT_RAG_CONFIG,
  type ChatMessage,
  type ConversationSummary,
  type DrawerTab,
  type PerformanceRecord,
  type RagConfig,
  type StatusResponse,
  type ThemeMode,
} from './types/rag';

const CONFIG_STORAGE_KEY = 'folio_rag_config_v1';
const THEME_STORAGE_KEY = 'folio_theme_v1';
const ACTIVE_CONV_STORAGE_KEY = 'folio_active_conv_v1';
const SIDEBAR_STORAGE_KEY = 'folio_sidebar_open_v1';

function loadInitialConfig(): RagConfig {
  try {
    const saved = localStorage.getItem(CONFIG_STORAGE_KEY);
    if (!saved) return DEFAULT_RAG_CONFIG;
    const parsed = JSON.parse(saved) as Partial<RagConfig>;
    return {
      ...DEFAULT_RAG_CONFIG,
      ...parsed,
      // Never persist API keys in localStorage
      google_api_key: '',
      backend_api_key: '',
    };
  } catch {
    return DEFAULT_RAG_CONFIG;
  }
}

function loadInitialTheme(): ThemeMode {
  try {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    // ignore storage errors
  }
  return 'light';
}

function loadInitialSidebarOpen(): boolean {
  try {
    const saved = localStorage.getItem(SIDEBAR_STORAGE_KEY);
    if (saved === 'true') return true;
    if (saved === 'false') return false;
  } catch {
    // ignore
  }
  return typeof window !== 'undefined' ? window.innerWidth >= 960 : true;
}

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(loadInitialTheme);
  const [config, setConfig] = useState<RagConfig>(loadInitialConfig);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [loadingConversations, setLoadingConversations] = useState(false);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(loadInitialSidebarOpen);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [perfHistory, setPerfHistory] = useState<PerformanceRecord[]>([]);
  const [input, setInput] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);

  const [healthState, setHealthState] = useState<'ok' | 'checking' | 'offline'>('checking');
  const [apiVersion, setApiVersion] = useState<string | undefined>(undefined);

  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [loadingStatus, setLoadingStatus] = useState(false);
  const [statusError, setStatusError] = useState<string | null>(null);

  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerTab, setDrawerTab] = useState<DrawerTab>('knowledge');

  const abortRef = useRef<AbortController | null>(null);
  const scrollAnchorRef = useRef<HTMLDivElement | null>(null);

  // Sync theme attribute to <html>
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore
    }
  }, [theme]);

  // Persist non-secret config to localStorage
  useEffect(() => {
    try {
      const { google_api_key: _g, backend_api_key: _b, ...safeConfig } = config;
      localStorage.setItem(CONFIG_STORAGE_KEY, JSON.stringify(safeConfig));
    } catch {
      // ignore
    }
  }, [config]);

  // Health polling on load + every 30s
  useEffect(() => {
    let active = true;

    const ping = async () => {
      try {
        const res = await checkHealth();
        if (!active) return;
        setHealthState(res.status === 'ok' ? 'ok' : 'offline');
        setApiVersion(res.version);
      } catch {
        if (!active) return;
        setHealthState('offline');
      }
    };

    void ping();
    const id = window.setInterval(ping, 30000);
    return () => {
      active = false;
      window.clearInterval(id);
    };
  }, []);

  // Fetch /status
  const fetchStatus = useCallback(async () => {
    setLoadingStatus(true);
    setStatusError(null);
    try {
      const res = await getStatus(config.backend_api_key);
      setStatus(res);
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : 'Unable to fetch corpus status.');
    } finally {
      setLoadingStatus(false);
    }
  }, [config.backend_api_key]);

  useEffect(() => {
    void fetchStatus();
  }, [fetchStatus]);

  // Persist sidebar open/collapsed preference
  useEffect(() => {
    try {
      localStorage.setItem(SIDEBAR_STORAGE_KEY, String(sidebarOpen));
    } catch {
      // ignore
    }
  }, [sidebarOpen]);

  // Fetch saved conversations list
  const refreshConversations = useCallback(async (): Promise<ConversationSummary[]> => {
    setLoadingConversations(true);
    try {
      const list = await listConversations(config.backend_api_key);
      setConversations(list);
      return list;
    } catch {
      return [];
    } finally {
      setLoadingConversations(false);
    }
  }, [config.backend_api_key]);

  // Restore conversation list & last active conversation on mount / API key change
  useEffect(() => {
    let cancelled = false;
    const initHistory = async () => {
      const list = await refreshConversations();
      if (cancelled) return;
      let savedId: string | null = null;
      try {
        savedId = localStorage.getItem(ACTIVE_CONV_STORAGE_KEY);
      } catch {
        // ignore
      }
      if (savedId && list.some((c) => c.id === savedId)) {
        try {
          const detail = await getConversation(savedId, config.backend_api_key);
          if (!cancelled) {
            setActiveConversationId(detail.id);
            setMessages(detail.messages);
          }
        } catch {
          // ignore load error
        }
      }
    };
    void initHistory();
    return () => {
      cancelled = true;
    };
  }, [refreshConversations, config.backend_api_key]);

  // Gentle auto-scroll on new messages / streaming updates
  useEffect(() => {
    scrollAnchorRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages]);

  const sendMessage = async (promptText?: string) => {
    const query = (promptText ?? input).trim();
    if (!query || isStreaming) return;

    let convId = activeConversationId;
    if (!convId) {
      try {
        const created = await createConversation(query.slice(0, 60), config.backend_api_key);
        convId = created.id;
        setActiveConversationId(created.id);
        setConversations((prev) => [created, ...prev]);
        try {
          localStorage.setItem(ACTIVE_CONV_STORAGE_KEY, created.id);
        } catch {
          // ignore
        }
      } catch {
        // Continue even if conversation creation fails (e.g. offline)
      }
    }

    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: query,
      timestamp: Date.now(),
    };

    const assistantId = `assistant-${Date.now() + 1}`;
    const assistantPlaceholder: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      steps: [],
      isStreaming: true,
      timestamp: Date.now(),
    };

    // Build clean history from prior turns
    const history = messages
      .filter((m) => !m.error && m.content.trim().length > 0)
      .map((m) => ({ role: m.role, content: m.content }));

    setMessages((prev) => [...prev, userMsg, assistantPlaceholder]);
    setInput('');
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const result = await streamChat(
        {
          query,
          history,
          config,
          conversationId: convId ?? undefined,
          signal: controller.signal,
        },
        {
          onUpdate: ({ steps, thinking, answer }) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, steps, thinking, content: answer } : m
              )
            );
          },
          onMetadata: (metadata) => {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, metadata } : m))
            );
          },
        }
      );

      if (result.metadata) {
        const ret = result.metadata.retrieve_s;
        const tot = result.metadata.total_s;
        const gen = Math.max(0, tot - ret);
        const words = result.answer ? result.answer.trim().split(/\s+/).filter(Boolean).length : 0;
        setPerfHistory((prev) => [
          ...prev,
          {
            id: assistantId,
            query,
            provider: config.llm_provider,
            model: config.model_name,
            retrieve_s: ret,
            generate_s: gen,
            total_s: tot,
            searches: result.metadata!.tool_calls.length,
            sources: result.metadata!.sources.length,
            est_tokens: Math.round(words * 1.3),
            timestamp: Date.now(),
          },
        ]);
      }

      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId ? { ...m, isStreaming: false } : m
        )
      );
    } catch (err) {
      const isAbort = err instanceof DOMException && err.name === 'AbortError';
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? {
                ...m,
                isStreaming: false,
                error: isAbort
                  ? undefined
                  : err instanceof Error
                    ? err.message
                    : 'Request failed. Please verify the backend server is running.',
              }
            : m
        )
      );
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
      void refreshConversations();
    }
  };

  const handleStop = () => {
    abortRef.current?.abort();
  };

  const handleNewChat = () => {
    abortRef.current?.abort();
    setActiveConversationId(null);
    setMessages([]);
    setInput('');
    setIsStreaming(false);
    try {
      localStorage.removeItem(ACTIVE_CONV_STORAGE_KEY);
    } catch {
      // ignore
    }
  };

  const handleSelectConversation = async (id: string) => {
    if (id === activeConversationId && messages.length > 0) return;
    abortRef.current?.abort();
    setIsStreaming(false);
    setActiveConversationId(id);
    try {
      localStorage.setItem(ACTIVE_CONV_STORAGE_KEY, id);
    } catch {
      // ignore
    }
    try {
      const detail = await getConversation(id, config.backend_api_key);
      setMessages(detail.messages);
    } catch {
      setMessages([]);
    }
    if (typeof window !== 'undefined' && window.innerWidth < 840) {
      setSidebarOpen(false);
    }
  };

  const handleRenameConversation = async (id: string, title: string) => {
    const updated = await renameConversation(id, title, config.backend_api_key);
    setConversations((prev) => prev.map((c) => (c.id === id ? updated : c)));
  };

  const handleDeleteConversation = async (id: string) => {
    await deleteConversation(id, config.backend_api_key);
    setConversations((prev) => prev.filter((c) => c.id !== id));
    if (activeConversationId === id) {
      handleNewChat();
    }
  };

  const handleOpenDrawer = (tab: DrawerTab) => {
    if (drawerOpen && drawerTab === tab) {
      setDrawerOpen(false);
    } else {
      setDrawerTab(tab);
      setDrawerOpen(true);
    }
  };

  return (
    <div className="app-shell">
      <Header
        healthState={healthState}
        apiVersion={apiVersion}
        status={status}
        sidebarOpen={sidebarOpen}
        drawerOpen={drawerOpen}
        drawerTab={drawerTab}
        theme={theme}
        hasMessages={messages.length > 0}
        onToggleSidebar={() => setSidebarOpen((o) => !o)}
        onOpenDrawer={handleOpenDrawer}
        onNewChat={handleNewChat}
        onToggleTheme={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
      />

      <div className="app-body">
        <ChatSidebar
          open={sidebarOpen}
          conversations={conversations}
          activeId={activeConversationId}
          loading={loadingConversations}
          onSelect={(id) => void handleSelectConversation(id)}
          onNewChat={handleNewChat}
          onRename={handleRenameConversation}
          onDelete={handleDeleteConversation}
          onClose={() => setSidebarOpen(false)}
        />

        <main className="chat-main">
          <div className="chat-scroll">
            <div className="chat-column">
              {messages.length === 0 ? (
                <EmptyState status={status} onSelectPrompt={(q) => void sendMessage(q)} />
              ) : (
                <div className="message-list">
                  {messages.map((msg) => (
                    <ChatMessageItem key={msg.id} message={msg} />
                  ))}
                </div>
              )}
              <div ref={scrollAnchorRef} />
            </div>
          </div>

          <ChatComposer
            value={input}
            onChange={setInput}
            onSubmit={() => void sendMessage()}
            onStop={handleStop}
            isStreaming={isStreaming}
            config={config}
            onOpenConfig={() => handleOpenDrawer('config')}
          />
        </main>
      </div>

      <SlideOverDrawer
        open={drawerOpen}
        tab={drawerTab}
        onTabChange={setDrawerTab}
        onClose={() => setDrawerOpen(false)}
        status={status}
        loadingStatus={loadingStatus}
        statusError={statusError}
        onRefreshStatus={() => void fetchStatus()}
        config={config}
        onConfigChange={setConfig}
        perfHistory={perfHistory}
        onClearPerf={() => setPerfHistory([])}
      />
    </div>
  );
}
