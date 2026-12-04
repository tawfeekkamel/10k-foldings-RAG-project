import { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  FileText,
  Loader2,
  RefreshCw,
  Upload,
  XCircle,
} from 'lucide-react';
import { getJobStatus, uploadFiling } from '../api/client';
import type { JobStatus, StatusResponse } from '../types/rag';

interface KnowledgeBasePanelProps {
  status: StatusResponse | null;
  loadingStatus: boolean;
  statusError: string | null;
  apiKey?: string;
  onRefreshStatus: () => void;
}

export function KnowledgeBasePanel({
  status,
  loadingStatus,
  statusError,
  apiKey,
  onRefreshStatus,
}: KnowledgeBasePanelProps) {
  const [sector, setSector] = useState('Technology');
  const [company, setCompany] = useState('');
  const [year, setYear] = useState(2025);
  const [force, setForce] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [duplicateNotice, setDuplicateNotice] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const pollTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (pollTimerRef.current !== null) {
        window.clearInterval(pollTimerRef.current);
      }
    };
  }, []);

  const stopPolling = () => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  const startPollingJob = (jobId: string) => {
    stopPolling();
    const poll = async () => {
      try {
        const job = await getJobStatus(jobId, apiKey);
        setActiveJob(job);
        if (job.status === 'completed' || job.status === 'failed') {
          stopPolling();
          if (job.status === 'completed') {
            onRefreshStatus();
          }
        }
      } catch (err) {
        stopPolling();
        setUploadError(
          err instanceof Error ? err.message : 'Failed to poll ingestion job status.'
        );
      }
    };

    void poll();
    pollTimerRef.current = window.setInterval(poll, 2000);
  };

  const handleFilePick = (file: File | null) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setUploadError('Only PDF files are supported for 10-K ingestion.');
      return;
    }
    setUploadError(null);
    setDuplicateNotice(null);
    setSelectedFile(file);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile || !sector.trim() || !company.trim()) return;

    setSubmitting(true);
    setUploadError(null);
    setDuplicateNotice(null);
    setActiveJob(null);

    try {
      const res = await uploadFiling({
        file: selectedFile,
        sector,
        company,
        year,
        force,
        apiKey,
      });

      if (res.status === 'duplicate') {
        setDuplicateNotice(res.message);
      } else if (res.job_id) {
        setActiveJob({
          job_id: res.job_id,
          status: 'queued',
          sector: sector.trim(),
          company: company.trim(),
          year,
          filename: selectedFile.name,
          chunks_created: 0,
          error: null,
          elapsed_s: 0,
        });
        setSelectedFile(null);
        if (fileInputRef.current) fileInputRef.current.value = '';
        startPollingJob(res.job_id);
      }
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Upload failed.');
    } finally {
      setSubmitting(false);
    }
  };

  const totalChunks = status?.total_chunks ?? 0;
  const companiesMap = status?.companies ?? {};
  const sectorsMap = status?.sectors ?? {};
  const companyCount = Object.keys(companiesMap).length;
  const sectorEntries = Object.entries(sectorsMap);

  return (
    <>
      <section className="panel-section">
        <div className="section-header">
          <h3 className="section-title">Indexed Corpus</h3>
          <button
            type="button"
            className="btn-ghost"
            onClick={onRefreshStatus}
            disabled={loadingStatus}
          >
            <RefreshCw size={12} className={loadingStatus ? 'step-icon searching' : ''} />
            <span>Refresh</span>
          </button>
        </div>

        <div className="stats-card">
          <div className="stat-tile">
            <span className="stat-value">{totalChunks.toLocaleString()}</span>
            <span className="stat-label">Indexed Chunks</span>
          </div>
          <div className="stat-tile">
            <span className="stat-value">{companyCount}</span>
            <span className="stat-label">Companies</span>
          </div>
        </div>

        {statusError && (
          <div className="notice-card error">
            <span className="notice-title">
              <XCircle size={14} />
              <span>Status unavailable</span>
            </span>
            <span>{statusError}</span>
          </div>
        )}

        {sectorEntries.length > 0 ? (
          <div className="sector-list">
            {sectorEntries.map(([secName, comps]) => (
              <div key={secName} className="sector-group">
                <div className="sector-name">{secName}</div>
                <div className="company-list">
                  {comps.map((comp) => (
                    <div key={comp} className="company-item">
                      <span>{comp}</span>
                      <span className="company-chunks">
                        {(companiesMap[comp] ?? 0).toLocaleString()} chunks
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        ) : (
          !statusError && (
            <div className="notice-card info">
              <span>No filings indexed yet. Upload a Form 10-K PDF below to begin.</span>
            </div>
          )
        )}
      </section>

      <section className="panel-section">
        <div className="section-header">
          <h3 className="section-title">Ingest Form 10-K PDF</h3>
        </div>

        <form onSubmit={handleSubmit} className="panel-section" style={{ gap: '12px' }}>
          <div className="field-row">
            <label className="field-group">
              <span className="field-label">Sector</span>
              <input
                type="text"
                className="text-input"
                value={sector}
                onChange={(e) => setSector(e.target.value)}
                placeholder="e.g. Technology"
                required
              />
            </label>

            <label className="field-group">
              <span className="field-label">Fiscal Year</span>
              <input
                type="number"
                className="text-input"
                value={year}
                min={1995}
                max={2035}
                onChange={(e) => setYear(Number(e.target.value))}
                required
              />
            </label>
          </div>

          <label className="field-group">
            <span className="field-label">Company Name</span>
            <input
              type="text"
              className="text-input"
              value={company}
              onChange={(e) => setCompany(e.target.value)}
              placeholder="e.g. NVIDIA Corporation"
              required
            />
          </label>

          <div
            className={`dropzone ${dragging ? 'dragging' : ''}`}
            role="button"
            tabIndex={0}
            onClick={() => fileInputRef.current?.click()}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              const file = e.dataTransfer.files?.[0] ?? null;
              handleFilePick(file);
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,application/pdf"
              style={{ display: 'none' }}
              onChange={(e) => handleFilePick(e.target.files?.[0] ?? null)}
            />
            {selectedFile ? (
              <>
                <FileText size={20} style={{ color: 'var(--accent-text)' }} />
                <span className="dropzone-title">{selectedFile.name}</span>
                <span className="dropzone-sub">
                  {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB · Click to change
                </span>
              </>
            ) : (
              <>
                <Upload size={18} style={{ color: 'var(--text-muted)' }} />
                <span className="dropzone-title">Drop 10-K PDF or click to browse</span>
                <span className="dropzone-sub">Parsed via Docling & indexed into ChromaDB</span>
              </>
            )}
          </div>

          <div className="toggle-row">
            <div className="toggle-text">
              <span className="toggle-title">Force re-index</span>
              <span className="toggle-desc">Bypass duplicate check for existing filings</span>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={force}
              className={`switch ${force ? 'checked' : ''}`}
              onClick={() => setForce((prev) => !prev)}
            >
              <span className="switch-thumb" />
            </button>
          </div>

          <button
            type="submit"
            className="btn-primary"
            disabled={submitting || !selectedFile || !sector.trim() || !company.trim()}
          >
            {submitting ? (
              <>
                <Loader2 size={14} className="step-icon searching" />
                <span>Uploading…</span>
              </>
            ) : (
              <>
                <Upload size={14} />
                <span>Index Filing</span>
              </>
            )}
          </button>
        </form>

        {duplicateNotice && (
          <div className="notice-card warning">
            <span className="notice-title">
              <AlertTriangle size={14} />
              <span>Already Indexed</span>
            </span>
            <span>{duplicateNotice}</span>
          </div>
        )}

        {uploadError && (
          <div className="notice-card error">
            <span className="notice-title">
              <XCircle size={14} />
              <span>Ingestion Error</span>
            </span>
            <span>{uploadError}</span>
          </div>
        )}

        {activeJob && (
          <div
            className={`notice-card ${
              activeJob.status === 'completed'
                ? 'success'
                : activeJob.status === 'failed'
                  ? 'error'
                  : 'info'
            }`}
          >
            <span className="notice-title">
              {(activeJob.status === 'queued' || activeJob.status === 'processing') && (
                <Loader2 size={14} className="step-icon searching" />
              )}
              {activeJob.status === 'completed' && <CheckCircle2 size={14} />}
              {activeJob.status === 'failed' && <XCircle size={14} />}
              <span>
                {activeJob.status === 'queued' && 'Queued for ingestion'}
                {activeJob.status === 'processing' && 'Parsing & embedding 10-K…'}
                {activeJob.status === 'completed' && 'Ingestion complete'}
                {activeJob.status === 'failed' && 'Ingestion failed'}
              </span>
            </span>
            <span>
              {activeJob.company} ({activeJob.sector}) · {activeJob.filename}
            </span>
            {activeJob.status === 'completed' && (
              <span className="notice-meta">
                {activeJob.chunks_created.toLocaleString()} chunks indexed in{' '}
                {activeJob.elapsed_s.toFixed(1)}s
              </span>
            )}
            {activeJob.error && <span>{activeJob.error}</span>}
          </div>
        )}
      </section>
    </>
  );
}
