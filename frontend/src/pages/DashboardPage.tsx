import { useCallback, useEffect, useMemo, useState } from 'react';
import { toApiError, type ApiError } from '../api/client';
import { getHistory } from '../api/endpoints';
import type { BatchSummary, HistoryResponse } from '../api/types';
import { ModeBadge, StatusBadge } from '../components/Badges';
import { StatCard } from '../components/StatCard';
import { ErrorPanel, LoadingPanel, Notice } from '../components/States';
import {
  formatDateTime,
  formatInteger,
  formatPercent,
  pluralize,
} from '../lib/format';
import { GEMINI_MODE_LABELS } from '../lib/labels';
import { inspectionHref, historyHref } from '../lib/router';
import { useAppContext, useThresholds } from '../state/AppContext';

const HISTORY_WINDOW = 100;

interface Aggregates {
  batches: number;
  inspected: number;
  conforming: number;
  nonConforming: number;
  verification: number;
  active: number;
  failed: number;
}

function aggregate(items: readonly BatchSummary[]): Aggregates {
  const totals: Aggregates = {
    batches: items.length,
    inspected: 0,
    conforming: 0,
    nonConforming: 0,
    verification: 0,
    active: 0,
    failed: 0,
  };
  for (const item of items) {
    totals.inspected += item.inspected_products;
    totals.conforming += item.conforming_count;
    totals.nonConforming += item.non_conforming_count;
    totals.verification += item.verification_count;
    if (item.status === 'PENDING' || item.status === 'PROCESSING') totals.active += 1;
    if (item.status === 'FAILED') totals.failed += 1;
  }
  return totals;
}

function RecentBatchesTable({ items }: { items: readonly BatchSummary[] }) {
  if (items.length === 0) {
    return (
      <div className="empty-inline">
        <p>Aucune inspection pour le moment.</p>
        <a className="btn btn--primary btn--small" href="#/upload">
          Lancer une première inspection
        </a>
      </div>
    );
  }

  return (
    <div className="table-wrap">
      <table className="data-table data-table--dense">
        <thead>
          <tr>
            <th scope="col">#</th>
            <th scope="col">Fichier</th>
            <th scope="col">Statut</th>
            <th scope="col" title="Flacons inspectés">Flacons</th>
            <th scope="col" title="Conformes / Non conformes / À vérifier">
              Verdicts <span className="th-hint">C · NC · AV</span>
            </th>
            <th scope="col">Créée le</th>
            <th scope="col" aria-label="Actions" />
          </tr>
        </thead>
        <tbody>
          {items.map((batch) => (
            <tr key={batch.id}>
              <td className="cell-id">#{batch.id}</td>
              <td className="cell-file cell-file--short" title={batch.original_filename}>
                {batch.original_filename}
              </td>
              <td>
                <StatusBadge status={batch.status} />
              </td>
              <td>{formatInteger(batch.inspected_products)}</td>
              <td>
                <span className="mini-verdicts">
                  <span className="mini-verdict mini-verdict--ok" title="Conformes">
                    {formatInteger(batch.conforming_count)}
                  </span>
                  <span className="mini-verdict mini-verdict--danger" title="Non conformes">
                    {formatInteger(batch.non_conforming_count)}
                  </span>
                  <span className="mini-verdict mini-verdict--warning" title="À vérifier">
                    {formatInteger(batch.verification_count)}
                  </span>
                </span>
              </td>
              <td className="cell-date">{formatDateTime(batch.created_at)}</td>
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
  );
}

export function DashboardPage() {
  const { health, healthError, healthLoading, settings, refreshHealth } = useAppContext();
  const thresholds = useThresholds();

  const [history, setHistory] = useState<HistoryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<ApiError | null>(null);
  const [reloadKey, setReloadKey] = useState(0);

  const loadHistory = useCallback(async (signal?: AbortSignal) => {
    const data = await getHistory({ page: 1, limit: HISTORY_WINDOW }, signal);
    setHistory(data);
    setError(null);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    loadHistory(controller.signal)
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setError(toApiError(err));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [loadHistory, reloadKey]);

  // Refresh automatically while a recent inspection is still running.
  useEffect(() => {
    const hasActive = history?.items.some(
      (item) => item.status === 'PENDING' || item.status === 'PROCESSING',
    );
    if (!hasActive) return;
    const timer = window.setTimeout(() => setReloadKey((key) => key + 1), 2500);
    return () => window.clearTimeout(timer);
  }, [history, reloadKey]);

  const aggregates = useMemo(() => aggregate(history?.items ?? []), [history]);
  const conformityRate =
    aggregates.inspected > 0 ? (aggregates.conforming / aggregates.inspected) * 100 : null;
  const verdictTotal =
    aggregates.conforming + aggregates.nonConforming + aggregates.verification;
  // The backend exposes the full batch count via history.total, while the KPI
  // totals are aggregated from the batches loaded in the current window.
  const windowed = Boolean(history && history.total > aggregates.batches);
  const unavailableNote = error ? 'Données indisponibles' : 'Chargement…';
  const loadedNote = history
    ? windowed
      ? `Calculé sur les ${aggregates.batches} dernières inspections (sur ${formatInteger(history.total)}).`
      : `Calculé sur ${aggregates.batches} ${pluralize(aggregates.batches, 'inspection')}.`
    : unavailableNote;
  const failedHint = windowed
    ? `${formatInteger(aggregates.failed)} en échec sur les ${aggregates.batches} dernières`
    : `${formatInteger(aggregates.failed)} en échec`;
  const inspectionsHint = history
    ? aggregates.active > 0
      ? `${aggregates.active} en cours · ${failedHint}`
      : failedHint
    : unavailableNote;
  const conformityHint = !history
    ? unavailableNote
    : windowed
      ? 'Flacons CONFORME / inspectés (fenêtre affichée)'
      : 'Flacons CONFORME / flacons inspectés';
  // While the history request has not succeeded, no value is invented: the
  // KPI cards show a dash instead of a misleading zero.
  const kpiValue = (value: number): string => (history ? formatInteger(value) : '—');

  const retryAll = () => {
    setReloadKey((key) => key + 1);
    void refreshHealth();
  };

  return (
    <div className="page-stack">
      <header className="page-header">
        <div>
          <p className="eyebrow">Tableau de bord</p>
          <h1>Vue d’ensemble de l’inspection</h1>
          <p className="page-header__subtitle">
            Suivi des inspections de flacons cosmétiques&nbsp;: conformité, flacons à vérifier et état
            du système.
          </p>
        </div>
        <div className="page-header__actions">
          <a className="btn btn--primary" href="#/upload">
            + Nouvelle inspection
          </a>
        </div>
      </header>

      {healthError ? (
        <Notice tone="danger" title="Backend injoignable">
          {healthError.message} Vérifiez que le serveur FastAPI est démarré sur le port 8000.
        </Notice>
      ) : null}
      {health && health.status === 'degraded' ? (
        <Notice tone="warning" title="Backend dégradé">
          Un composant du backend a signalé un problème&nbsp;: base de données{' '}
          <code>{health.database.status}</code>, YOLO{' '}
          <code>{health.yolo.available ? 'disponible' : 'indisponible'}</code>.
        </Notice>
      ) : null}
      {health?.gemini.mode === 'mock' ? (
        <Notice tone="mock" title="Mode simulation actif">
          Les inspections produisent des résultats <strong>SIMULÉS</strong> (clairement étiquetés)
          sans appeler l’API Gemini.
        </Notice>
      ) : null}
      {health?.gemini.mode === 'unconfigured' ? (
        <Notice tone="warning" title="Analyse Gemini non configurée">
          Le mode réel est demandé mais aucune clé API n’est configurée côté backend&nbsp;: les
          flacons seront classés <strong>A_VERIFIER</strong> par repli sécurisé.
        </Notice>
      ) : null}

      <section className="stats-grid" aria-label="Indicateurs clés">
        <StatCard
          label="Inspections"
          value={history ? formatInteger(history.total) : '—'}
          hint={inspectionsHint}
          tone="info"
          icon="▤"
        />
        <StatCard
          label="Flacons inspectés"
          value={history ? kpiValue(aggregates.inspected) : loading ? '…' : '—'}
          hint={loadedNote}
          tone="neutral"
          icon="◉"
        />
        <StatCard
          label="Taux de conformité"
          value={conformityRate === null ? '—' : formatPercent(conformityRate, 1)}
          hint={conformityHint}
          tone="success"
          icon="✓"
        />
        <StatCard
          label="Non conformes"
          value={history ? kpiValue(aggregates.nonConforming) : loading ? '…' : '—'}
          hint="Verdict NON_CONFORME"
          tone="danger"
          icon="✕"
        />
        <StatCard
          label="À vérifier"
          value={history ? kpiValue(aggregates.verification) : loading ? '…' : '—'}
          hint="Contrôle humain requis (A_VERIFIER)"
          tone="warning"
          icon="!"
        />
      </section>

      {verdictTotal > 0 ? (
        <section className="card card--compact">
          <div className="card__head">
            <h2>Répartition des verdicts</h2>
            <span className="muted">{loadedNote}</span>
          </div>
          <div
            className="verdict-bar"
            role="img"
            aria-label={`${aggregates.conforming} conformes, ${aggregates.nonConforming} non conformes, ${aggregates.verification} à vérifier`}
          >
            <span
              className="verdict-bar__seg verdict-bar__seg--ok"
              style={{ width: `${(aggregates.conforming / verdictTotal) * 100}%` }}
            />
            <span
              className="verdict-bar__seg verdict-bar__seg--danger"
              style={{ width: `${(aggregates.nonConforming / verdictTotal) * 100}%` }}
            />
            <span
              className="verdict-bar__seg verdict-bar__seg--warning"
              style={{ width: `${(aggregates.verification / verdictTotal) * 100}%` }}
            />
          </div>
          <ul className="verdict-legend">
            <li>
              <span className="legend-dot legend-dot--ok" /> Conformes{' '}
              <strong>{formatInteger(aggregates.conforming)}</strong>
            </li>
            <li>
              <span className="legend-dot legend-dot--danger" /> Non conformes{' '}
              <strong>{formatInteger(aggregates.nonConforming)}</strong>
            </li>
            <li>
              <span className="legend-dot legend-dot--warning" /> À vérifier{' '}
              <strong>{formatInteger(aggregates.verification)}</strong>
            </li>
          </ul>
        </section>
      ) : null}

      <div className="dashboard-grid">
        <section className="card dashboard-grid__main">
          <div className="card__head">
            <h2>Dernières inspections</h2>
            <div className="card__head-actions">
              <button
                type="button"
                className="btn btn--small btn--ghost"
                onClick={() => setReloadKey((key) => key + 1)}
                disabled={loading}
              >
                Rafraîchir
              </button>
              <a className="btn btn--small btn--ghost" href={historyHref()}>
                Tout l’historique
              </a>
            </div>
          </div>

          {error ? (
            <ErrorPanel
              error={error}
              title="Impossible de charger les inspections"
              onRetry={() => setReloadKey((key) => key + 1)}
            />
          ) : loading && !history ? (
            <LoadingPanel label="Chargement des inspections…" />
          ) : (
            <RecentBatchesTable items={(history?.items ?? []).slice(0, 6)} />
          )}

          {aggregates.active > 0 ? (
            <div className="active-strip">
              <span className="spinner spinner--xs" aria-hidden="true" />
              <span className="muted">
                {aggregates.active} inspection{aggregates.active > 1 ? 's' : ''} en cours —
                actualisation automatique…
              </span>
            </div>
          ) : null}
        </section>

        <aside className="card dashboard-grid__side">
          <div className="card__head">
            <h2>Système &amp; configuration</h2>
          </div>
          {healthLoading && !health ? (
            <LoadingPanel label="Vérification du système…" />
          ) : health ? (
            <dl className="kv-list">
              <div>
                <dt>API</dt>
                <dd>
                  <span className={`dot dot--${health.status === 'ok' ? 'ok' : 'warning'}`} />{' '}
                  {health.status === 'ok' ? 'Opérationnelle' : 'Dégradée'} · v{health.version}
                </dd>
              </div>
              <div>
                <dt>Base de données</dt>
                <dd>
                  <span className={`dot dot--${health.database.status === 'ok' ? 'ok' : 'danger'}`} />{' '}
                  {health.database.engine.toUpperCase()} — {health.database.status}
                </dd>
              </div>
              <div>
                <dt>Vision (YOLOv8n + ByteTrack)</dt>
                <dd>
                  <span className={`dot dot--${health.yolo.available ? 'ok' : 'danger'}`} />{' '}
                  {health.yolo.available ? 'Disponible' : 'Indisponible'}
                  {health.yolo.version ? ` · Ultralytics ${health.yolo.version}` : ''}
                </dd>
              </div>
              <div>
                <dt>Décision IA (Gemini)</dt>
                <dd>
                  <ModeBadge mode={health.gemini.mode} />{' '}
                  <span className="muted">
                    {GEMINI_MODE_LABELS[health.gemini.mode]} · {health.gemini.model}
                  </span>
                </dd>
              </div>
              <div>
                <dt>Clé API Gemini</dt>
                <dd>
                  {health.gemini.api_key_configured
                    ? 'Configurée côté backend (jamais exposée)'
                    : 'Non configurée'}
                </dd>
              </div>
            </dl>
          ) : (
            <Notice tone="danger" title="Backend injoignable">
              {healthError?.message ?? 'Aucune réponse du serveur.'}
            </Notice>
          )}

          <div className="side-divider" />

          <h3 className="side-title">Seuils de décision en vigueur</h3>
          <dl className="kv-list kv-list--tight">
            <div>
              <dt>Non-conformité</dt>
              <dd>
                {thresholds
                  ? `≥ ${formatPercent(thresholds.defect_non_conforme_threshold * 100, 0)}`
                  : '—'}
              </dd>
            </div>
            <div>
              <dt>Vérification</dt>
              <dd>
                {thresholds
                  ? `≥ ${formatPercent(thresholds.defect_verifier_threshold * 100, 0)}`
                  : '—'}
              </dd>
            </div>
            <div>
              <dt>Netteté insuffisante</dt>
              <dd>
                {thresholds
                  ? `≥ ${formatPercent(thresholds.clarity_insufficient_threshold * 100, 0)}`
                  : '—'}
              </dd>
            </div>
          </dl>
          {thresholds === null ? (
            <p className="muted small">
              Seuils indisponibles&nbsp;: les paramètres du backend n’ont pas pu être chargés.
            </p>
          ) : settings?.thresholds_overridden ? (
            <p className="muted small">Seuils personnalisés via les paramètres.</p>
          ) : null}
          <a className="btn btn--small btn--ghost side-link" href="#/settings">
            Modifier les seuils
          </a>
          {healthError ? (
            <button type="button" className="btn btn--small btn--ghost" onClick={retryAll}>
              Réessayer la connexion
            </button>
          ) : null}
        </aside>
      </div>
    </div>
  );
}
