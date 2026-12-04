import { useState } from 'react';
import { Eye, EyeOff, RotateCcw } from 'lucide-react';
import {
  DEFAULT_RAG_CONFIG,
  PROVIDER_MODELS,
  RERANK_MODELS,
  type LLMProvider,
  type RagConfig,
  type RerankModel,
} from '../types/rag';

interface ConfigPanelProps {
  config: RagConfig;
  onChange: (next: RagConfig) => void;
}

export function ConfigPanel({ config, onChange }: ConfigPanelProps) {
  const [showGoogleKey, setShowGoogleKey] = useState(false);
  const [showBackendKey, setShowBackendKey] = useState(false);

  const update = <K extends keyof RagConfig>(key: K, value: RagConfig[K]) => {
    onChange({ ...config, [key]: value });
  };

  const handleProviderChange = (provider: LLMProvider) => {
    const models = PROVIDER_MODELS[provider];
    const nextModel = models[0].value;
    onChange({
      ...config,
      llm_provider: provider,
      model_name: nextModel,
    });
  };

  const handleReset = () => {
    onChange({
      ...DEFAULT_RAG_CONFIG,
      google_api_key: config.google_api_key,
      backend_api_key: config.backend_api_key,
    });
  };

  const availableModels = PROVIDER_MODELS[config.llm_provider];

  return (
    <>
      <section className="panel-section">
        <div className="section-header">
          <h3 className="section-title">Language Model</h3>
          <button type="button" className="btn-ghost" onClick={handleReset}>
            <RotateCcw size={12} />
            <span>Reset defaults</span>
          </button>
        </div>

        <div className="field-group">
          <span className="field-label">Provider</span>
          <div className="segmented" role="radiogroup" aria-label="LLM Provider">
            {(['Google', 'NVIDIA'] as LLMProvider[]).map((provider) => (
              <button
                key={provider}
                type="button"
                role="radio"
                aria-checked={config.llm_provider === provider}
                className={`segmented-btn ${config.llm_provider === provider ? 'active' : ''}`}
                onClick={() => handleProviderChange(provider)}
              >
                {provider}
              </button>
            ))}
          </div>
        </div>

        <label className="field-group">
          <span className="field-label">Model</span>
          <select
            className="select-input"
            value={config.model_name}
            onChange={(e) => update('model_name', e.target.value)}
          >
            {availableModels.map((m) => (
              <option key={m.value} value={m.value}>
                {m.label}
              </option>
            ))}
          </select>
        </label>

        {config.llm_provider === 'Google' && (
          <label className="field-group">
            <span className="field-label">
              <span>Google API Key</span>
              <span style={{ fontWeight: 400, color: 'var(--text-muted)' }}>Optional</span>
            </span>
            <div className="input-with-icon">
              <input
                type={showGoogleKey ? 'text' : 'password'}
                className="text-input"
                value={config.google_api_key}
                onChange={(e) => update('google_api_key', e.target.value)}
                placeholder="Overrides server GEMINI_API_KEY"
                autoComplete="off"
              />
              <button
                type="button"
                className="input-icon-btn"
                onClick={() => setShowGoogleKey((v) => !v)}
                aria-label={showGoogleKey ? 'Hide Google API key' : 'Show Google API key'}
              >
                {showGoogleKey ? <EyeOff size={14} /> : <Eye size={14} />}
              </button>
            </div>
          </label>
        )}

        <label className="field-group">
          <span className="field-label">
            <span>Backend X-API-Key</span>
            <span style={{ fontWeight: 400, color: 'var(--text-muted)' }}>Optional</span>
          </span>
          <div className="input-with-icon">
            <input
              type={showBackendKey ? 'text' : 'password'}
              className="text-input"
              value={config.backend_api_key}
              onChange={(e) => update('backend_api_key', e.target.value)}
              placeholder="Required only if APP_API_KEY is set"
              autoComplete="off"
            />
            <button
              type="button"
              className="input-icon-btn"
              onClick={() => setShowBackendKey((v) => !v)}
              aria-label={showBackendKey ? 'Hide backend API key' : 'Show backend API key'}
            >
              {showBackendKey ? <EyeOff size={14} /> : <Eye size={14} />}
            </button>
          </div>
        </label>
      </section>

      <section className="panel-section">
        <div className="section-header">
          <h3 className="section-title">Hybrid Retrieval</h3>
        </div>

        <label className="field-group">
          <span className="field-label">
            <span>Semantic Candidates (k_semantic)</span>
            <span className="field-value">{config.k_semantic}</span>
          </span>
          <input
            type="range"
            className="range-input"
            min={1}
            max={50}
            value={config.k_semantic}
            onChange={(e) => update('k_semantic', Number(e.target.value))}
          />
        </label>

        <label className="field-group">
          <span className="field-label">
            <span>BM25 Lexical Candidates (k_bm25)</span>
            <span className="field-value">{config.k_bm25}</span>
          </span>
          <input
            type="range"
            className="range-input"
            min={1}
            max={50}
            value={config.k_bm25}
            onChange={(e) => update('k_bm25', Number(e.target.value))}
          />
        </label>

        <label className="field-group">
          <span className="field-label">
            <span>Final Context Chunks (top_n)</span>
            <span className="field-value">{config.top_n}</span>
          </span>
          <input
            type="range"
            className="range-input"
            min={1}
            max={10}
            value={config.top_n}
            onChange={(e) => update('top_n', Number(e.target.value))}
          />
        </label>

        <label className="field-group">
          <span className="field-label">
            <span>RRF Fusion Constant (rrf_k)</span>
            <span className="field-value">{config.rrf_k}</span>
          </span>
          <input
            type="range"
            className="range-input"
            min={10}
            max={100}
            step={5}
            value={config.rrf_k}
            onChange={(e) => update('rrf_k', Number(e.target.value))}
          />
        </label>

        <label className="field-group">
          <span className="field-label">
            <span>Neighbor Chunk Expansion</span>
            <span className="field-value">±{config.expand_neighbors}</span>
          </span>
          <input
            type="range"
            className="range-input"
            min={0}
            max={2}
            value={config.expand_neighbors}
            onChange={(e) => update('expand_neighbors', Number(e.target.value))}
          />
        </label>
      </section>

      <section className="panel-section">
        <div className="section-header">
          <h3 className="section-title">Neural Reranking</h3>
        </div>

        <div className="toggle-row">
          <div className="toggle-text">
            <span className="toggle-title">Enable Cross-Encoder Rerank</span>
            <span className="toggle-desc">Re-scores RRF candidates for higher precision</span>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={config.use_rerank}
            className={`switch ${config.use_rerank ? 'checked' : ''}`}
            onClick={() => update('use_rerank', !config.use_rerank)}
          >
            <span className="switch-thumb" />
          </button>
        </div>

        {config.use_rerank && (
          <label className="field-group">
            <span className="field-label">Reranker Model</span>
            <select
              className="select-input"
              value={config.rerank_model}
              onChange={(e) => update('rerank_model', e.target.value as RerankModel)}
            >
              {RERANK_MODELS.map((m) => (
                <option key={m.value} value={m.value}>
                  {m.label}
                </option>
              ))}
            </select>
          </label>
        )}
      </section>
    </>
  );
}
