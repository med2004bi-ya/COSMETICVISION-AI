import { useCallback, useEffect, useState } from 'react';
import { toApiError, type ApiError } from '../api/client';
import { getHistory } from '../api/endpoints';
import type { BatchStatus, HistoryResponse } from '../api/types';
import { StatusBadge } from '../components/Badges';
import { ProgressBar } from '../components/ProgressBar';
import { ErrorPanel, LoadingPanel, Notice } from '../components/States';
import {
  classNames,
  formatDateTime,
  formatInteger,
  pluralize,
} from '../lib/format';
import { BATCH_STATUS_LABELS } from '../lib/labels';
import { inspectionHref } from '../lib/router';
import { paginationRange } from '../lib/inspections';

const STATUS_FILTERS: Array<{ value: BatchStatus | 'ALL'; label: string }> = [
  { value: 'ALL', label: 'Toutes' },
  { value: 'PENDING', label: BATCH_STATUS_LABELS.PENDING },
  { value: 'PROCESSING', label: BATCH_STATUS_LABELS.PROCESSING },
  { value: 'COMPLETED', label: BATCH_STATUS_LABELS.COMPLETED },
  { value: 'FAILED', label: BATCH_STATUS_LABELS.FAILED },
];

function initialStatusFilter(): BatchStatus | 'ALL' {
  const query = window.location.hash.split('?')[1] ?? '';
  const status = new URLSearchParams(query).get('status');
  if (status && STATUS_FILTERS.some((item) => item.value === status)) {
    return status as BatchStatus;
  }
  return 'ALL';
}

function progressTone(status: BatchStatus): 'info' | 'success' | 'warning' | 'danger' {
  if (status === 'COMPLETED') return 'success';
  if (status === 'FAILED') return 'danger';
  if (status === 'PROCESSING') return 'info';
  return 'warning';
}

export function HistoryPage() {
  const [statusFilter, setStatusFilter] = useState<BatchStatus | 'ALL'>(initialStatusFilter);
  const [page, setPage] = useState(1);
  const [limit, setLimit] = useState(20);
  const [data, setData] = useState<HistoryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<ApiError | null>(null);
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    const params = new URLSearchParams();
    if (statusFilter !== 'ALL') params.set('status', statusFilter);
    const query = params.toString();
    const nextHash = `#/history${query ? `?${query}` : ''}`;
    if (window.location.hash !== nextHash) {
      window.history.replaceState(null, '', nextHash);
    }
  }, [statusFilter]);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    getHistory(
      {
        page,
        limit,
        status: statusFilter === 'ALL' ? undefined : statusFilter,
      },
      controller.signal,
    )
      .then((response) => {
        setData(response);
        setError(null);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setError(toApiError(err));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [page, limit, statusFilter, reloadKey]);

  // Auto-refresh while visible batches are still queued or processing.
  const hasActive = Boolean(
    data?.items.some((item) => item.status === 'PENDING' || item.status === 'PROCESSING'),
  );
  useEffect(() => {
    if (!hasActive) return;
    const timer = window.setTimeout(() => setReloadKey((key) => key + 1), 3000);
    return () => window.clearTimeout(timer);
  }, [hasActive, reloadKey, data]);

  const refresh = useCallback(() => setReloadKey((key) => key + 1), []);

  const total = data?.total ?? 0;
  const range = paginationRange(page, limit, total);
  const items = data?.items ?? [];

  const changeFilter = (value: BatchStatus | 'ALL') => {
    setStatusFilter(value);
    setPage(1);
  };

  const changeLimit = (value: number) => {
    setLimit(value);
    setPage(1);
  };

  return (
    <div className="page-stack">
      <header className="page-header">
        <div>
          <p className="eyebrow">Historique</p>
          <h1>Toutes les inspections</h1>
          <p className="page-header__subtitle">
            Retrouvez les vidéos analysées, leur statut et les compteurs de verdicts. Les plus
            récentes apparaissent en premier.
          </p>
        </div>
        <div className="page-header__actions">
          <button type="button" className="btn btn--ghost" onClick={refresh} disabled={loading}>
            Rafraîchir
          </button>
          <a className="btn btn--primary" href="#/upload">
            + Nouvelle inspection
          </a>
        </div>
      </header>

      <section className="card">
        <div className="toolbar">
          <div className="filter-chips" role="group" aria-label="Filtrer par statut">
            {STATUS_FILTERS.map((item) => (
              <button
                key={item.value}
                type="button"
                className={classNames('filter-chip', statusFilter === item.value && 'filter-chip--active')}
                aria-pressed={statusFilter === item.value}
                onClick={() => changeFilter(item.value)}
              >
                {item.label}
              </button>
            ))}
          </div>
          <label className="select-field">
            <span>Par page</span>
            <select
              value={limit}
              onChange={(event) => changeLimit(Number(event.target.value))}
              aria-label="Nombre d’inspections par page"
            >
              {[10, 20, 50, 100].map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
            </select>
          </label>
        </div>

        {error ? (
          <ErrorPanel
            error={error}
            title="Impossible de charger l’historique"
            onRetry={refresh}
          />
        ) : loading && !data ? (
          <LoadingPanel label="Chargement de l’historique…" />
        ) : items.length === 0 ? (
          <div className="empty-inline">
            <p>
              {statusFilter === 'ALL'
                ? 'Aucune inspection enregistrée pour le moment.'
                : `Aucune inspection avec le statut « ${BATCH_STATUS_LABELS[statusFilter]} ».`}
            </p>
            {statusFilter === 'ALL' ? (
              <a className="btn btn--primary btn--small" href="#/upload">
                Lancer une inspection
              </a>
            ) : (
              <button
                type="button"
                className="btn btn--small btn--ghost"
                onClick={() => changeFilter('ALL')}
              >
                Voir toutes les inspections
              </button>
            )}
          </div>
        ) : (
          <>
            <div className={classNames('table-wrap', loading && 'table-wrap--loading')}>
              <table className="data-table data-table--history">
                <thead>
                  <tr>
                    <th scope="col">#</th>
                    <th scope="col">Fichier</th>
                    <th scope="col">Statut</th>
                    <th scope="col">Créée le</th>
                    <th scope="col">Flacons</th>
                    <th scope="col">Conforme</th>
                    <th scope="col">Non conforme</th>
                    <th scope="col">À vérifier</th>
                    <th scope="col">Progression</th>
                    <th scope="col" aria-label="Actions" />
                  </tr>
                </thead>
                <tbody>
                  {items.map((batch) => (
                    <tr key={batch.id}>
                      <td className="cell-id">#{batch.id}</td>
                      <td className="cell-file" title={batch.original_filename}>
                        {batch.original_filename}
                        {batch.is_mock ? <span className="inline-tag">SIMULÉ</span> : null}
                      </td>
                      <td>
                        <StatusBadge status={batch.status} />
                        {batch.error_message ? (
                          <span className="cell-error" title={batch.error_message}>
                            {batch.error_message}
                          </span>
                        ) : null}
                      </td>
                      <td className="cell-date">{formatDateTime(batch.created_at)}</td>
                      <td>
                        {formatInteger(batch.inspected_products)}
                        {batch.total_products > 0 ? ` / ${formatInteger(batch.total_products)}` : ''}
                      </td>
                      <td className="num num--ok">{formatInteger(batch.conforming_count)}</td>
                      <td className="num num--danger">{formatInteger(batch.non_conforming_count)}</td>
                      <td className="num num--warning">{formatInteger(batch.verification_count)}</td>
                      <td className="cell-progress">
                        <ProgressBar
                          value={batch.progress_percent}
                          tone={progressTone(batch.status)}
                          animated={batch.status === 'PROCESSING'}
                          showValue
                          label={`Progression de l’inspection ${batch.id}`}
                        />
                      </td>
                      <td className="cell-actions">
                        <a className="btn btn--small btn--ghost" href={inspectionHref(batch.id)}>
                          Ouvrir
                        </a>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="pagination">
              <span className="muted">
                {total > 0
                  ? `${range.from}–${range.to} sur ${formatInteger(total)} ${pluralize(total, 'inspection')}`
                  : 'Aucun résultat'}
                {loading ? ' · actualisation…' : ''}
              </span>
              <div className="pagination__controls">
                <button
                  type="button"
                  className="btn btn--small btn--ghost"
                  onClick={() => setPage((value) => Math.max(1, value - 1))}
                  disabled={page <= 1 || loading}
                >
                  ← Précédent
                </button>
                <span className="pagination__page">
                  Page {page} / {range.pages}
                </span>
                <button
                  type="button"
                  className="btn btn--small btn--ghost"
                  onClick={() => setPage((value) => Math.min(range.pages, value + 1))}
                  disabled={page >= range.pages || loading}
                >
                  Suivant →
                </button>
              </div>
            </div>
          </>
        )}
      </section>

      {hasActive ? (
        <Notice tone="info">Des inspections sont en cours&nbsp;: la liste s’actualise automatiquement.</Notice>
      ) : null}
    </div>
  );
}
