import { useEffect } from 'react';
import { Activity, Database, SlidersHorizontal, X } from 'lucide-react';
import type { DrawerTab, PerformanceRecord, RagConfig, StatusResponse } from '../types/rag';
import { ConfigPanel } from './ConfigPanel';
import { KnowledgeBasePanel } from './KnowledgeBasePanel';
import { PerformancePanel } from './PerformancePanel';

interface SlideOverDrawerProps {
  open: boolean;
  tab: DrawerTab;
  onTabChange: (tab: DrawerTab) => void;
  onClose: () => void;
  status: StatusResponse | null;
  loadingStatus: boolean;
  statusError: string | null;
  onRefreshStatus: () => void;
  config: RagConfig;
  onConfigChange: (next: RagConfig) => void;
  perfHistory: PerformanceRecord[];
  onClearPerf: () => void;
}

export function SlideOverDrawer({
  open,
  tab,
  onTabChange,
  onClose,
  status,
  loadingStatus,
  statusError,
  onRefreshStatus,
  config,
  onConfigChange,
  perfHistory,
  onClearPerf,
}: SlideOverDrawerProps) {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <>
      <div className="drawer-backdrop" onClick={onClose} aria-hidden="true" />
      <aside className="drawer-panel" role="dialog" aria-modal="true" aria-label="Workspace controls">
        <div className="drawer-header">
          <div className="drawer-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'knowledge'}
              className={`drawer-tab ${tab === 'knowledge' ? 'active' : ''}`}
              onClick={() => onTabChange('knowledge')}
            >
              <Database size={13} />
              <span>Knowledge Base</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'performance'}
              className={`drawer-tab ${tab === 'performance' ? 'active' : ''}`}
              onClick={() => onTabChange('performance')}
            >
              <Activity size={13} />
              <span>Performance</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'config'}
              className={`drawer-tab ${tab === 'config' ? 'active' : ''}`}
              onClick={() => onTabChange('config')}
            >
              <SlidersHorizontal size={13} />
              <span>RAG Config</span>
            </button>
          </div>

          <button
            type="button"
            className="icon-btn square"
            onClick={onClose}
            aria-label="Close panel"
          >
            <X size={16} />
          </button>
        </div>

        <div className="drawer-body">
          {tab === 'knowledge' ? (
            <KnowledgeBasePanel
              status={status}
              loadingStatus={loadingStatus}
              statusError={statusError}
              apiKey={config.backend_api_key}
              onRefreshStatus={onRefreshStatus}
            />
          ) : tab === 'performance' ? (
            <PerformancePanel records={perfHistory} onClear={onClearPerf} />
          ) : (
            <ConfigPanel config={config} onChange={onConfigChange} />
          )}
        </div>
      </aside>
    </>
  );
}
