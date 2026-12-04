import {
  Activity,
  BookOpen,
  Database,
  Moon,
  PanelLeft,
  Plus,
  SlidersHorizontal,
  Sun,
} from 'lucide-react';
import type { DrawerTab, StatusResponse, ThemeMode } from '../types/rag';

interface HeaderProps {
  healthState: 'ok' | 'checking' | 'offline';
  apiVersion?: string;
  status: StatusResponse | null;
  sidebarOpen: boolean;
  drawerOpen: boolean;
  drawerTab: DrawerTab;
  theme: ThemeMode;
  hasMessages: boolean;
  onToggleSidebar: () => void;
  onOpenDrawer: (tab: DrawerTab) => void;
  onNewChat: () => void;
  onToggleTheme: () => void;
}

export function Header({
  healthState,
  apiVersion,
  status,
  sidebarOpen,
  drawerOpen,
  drawerTab,
  theme,
  hasMessages,
  onToggleSidebar,
  onOpenDrawer,
  onNewChat,
  onToggleTheme,
}: HeaderProps) {
  const companyCount = status ? Object.keys(status.companies).length : 0;
  const chunkCount = status?.total_chunks ?? 0;

  const healthLabel =
    healthState === 'ok'
      ? apiVersion
        ? `API v${apiVersion}`
        : 'Connected'
      : healthState === 'checking'
        ? 'Connecting'
        : 'API Offline';

  return (
    <header className="top-header">
      <div className="header-left">
        <button
          type="button"
          className={`icon-btn square ${sidebarOpen ? 'active' : ''}`}
          onClick={onToggleSidebar}
          title={sidebarOpen ? 'Hide chat history' : 'Show chat history'}
          aria-label={sidebarOpen ? 'Hide chat history' : 'Show chat history'}
        >
          <PanelLeft size={16} />
        </button>

        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <BookOpen size={15} strokeWidth={2} />
          </div>
          <span className="brand-title">Folio</span>
          <span className="brand-divider" aria-hidden="true">
            /
          </span>
          <span className="brand-subtitle">10-K Financial Analyst</span>
        </div>

        <div
          className="health-pill"
          title={`Backend status: ${healthLabel}`}
          aria-live="polite"
        >
          <span className={`health-dot ${healthState}`} />
          <span>{healthLabel}</span>
        </div>
      </div>

      <div className="header-right">
        {hasMessages && (
          <button
            type="button"
            className="icon-btn"
            onClick={onNewChat}
            title="Start a new conversation"
          >
            <Plus size={15} />
            <span>New chat</span>
          </button>
        )}

        <button
          type="button"
          className={`corpus-pill ${drawerOpen && drawerTab === 'knowledge' ? 'active' : ''}`}
          onClick={() => onOpenDrawer('knowledge')}
          title="Knowledge Base & 10-K Ingestion"
        >
          <Database size={14} />
          <span>
            {companyCount > 0
              ? `${companyCount} filings · ${chunkCount.toLocaleString()} chunks`
              : 'Knowledge Base'}
          </span>
        </button>

        <button
          type="button"
          className={`icon-btn ${drawerOpen && drawerTab === 'performance' ? 'active' : ''}`}
          onClick={() => onOpenDrawer('performance')}
          title="Session Performance Report"
        >
          <Activity size={15} />
          <span>Performance</span>
        </button>

        <button
          type="button"
          className={`icon-btn ${drawerOpen && drawerTab === 'config' ? 'active' : ''}`}
          onClick={() => onOpenDrawer('config')}
          title="RAG & Model Configuration"
        >
          <SlidersHorizontal size={15} />
          <span>Config</span>
        </button>

        <button
          type="button"
          className="icon-btn square"
          onClick={onToggleTheme}
          title={theme === 'light' ? 'Switch to dark mode' : 'Switch to light mode'}
          aria-label={theme === 'light' ? 'Switch to dark mode' : 'Switch to light mode'}
        >
          {theme === 'light' ? <Moon size={15} /> : <Sun size={15} />}
        </button>
      </div>
    </header>
  );
}
