import { useCallback, useEffect, useMemo, useState } from 'react';
import { assetUrl, isAbortError, toApiError, type ApiError } from '../api/client';
import { getProgress, getResults } from '../api/endpoints';
import type {
  BatchProgress,
  BatchSummary,
  ProductInspection,
  Verdict,
} from '../api/types';
import { MockBadge, StatusBadge } from '../components/Badges';
import { ProductCard } from '../components/ProductCard';
import { ProductDetail } from '../components/ProductDetail';
import { ProgressBar } from '../components/ProgressBar';
import { EmptyPanel, ErrorPanel, LoadingPanel, Notice } from '../components/States';
import {
  classNames,
  formatDateTime,
  formatDuration,
  formatInteger,
  formatPercent,
  pluralize,
} from '../lib/format';
import { STAGE_LABELS } from '../lib/labels';
import {
  STAGE_ORDER,
  batchDurationSeconds,
  countVerdicts,
  filterProducts,
  isActiveStatus,
  pollIntervalMs,
  stageIndex,
} from '../lib/inspections';
import { useThresholds } from '../state/AppContext';

type VerdictFilter = Verdict | 'ALL';

function mergeLiveProgress(batch: BatchSummary, live: BatchProgress | null): BatchSummary {
  if (!live) return batch;
  return {
    ...batch,
    status: live.status,
    stage: live.stage,
    total_frames: live.total_frames,
    processed_frames: live.processed_frames,
    progress_percent: live.progress_percent,
    total_products: live.total_products,
    inspected_products: live.inspected_products,
    is_mock: live.is_mock ?? batch.is_mock,
    error_message: live.error_message,
  };
}

function StageStepper({ stage }: { stage: BatchSummary['stage'] }) {
  const current = stageIndex(stage);
  const failed = stage === 'failed';
  return (
    <ol className="stepper" aria-label="Étapes de l’inspection">
      {STAGE_ORDER.map((item, index) => {
        const state = failed
          ? index === 0
            ? 'failed'
            : 'todo'
          : index < current
            ? 'done'
            : index === current
              ? item === 'completed'
                ? 'done'
                : 'current'
              : 'todo';
        return (
          <li key={item} className={classNames('stepper__item', `stepper__item--${state}`)}>
            <span className="stepper__dot" aria-hidden="true">
              {state === 'done' ? '✓' : index + 1}
            </span>
            <span className="stepper__label">{STAGE_LABELS[item]}</span>
          </li>
        );
      })}
    </ol>
  );
}

export function InspectionPage({ batchId }: { batchId: number }) {
  const thresholds = useThresholds();

  const [batch, setBatch] = useState<BatchSummary | null>(null);
  const [products, setProducts] = useState<ProductInspection[]>([]);
  const [liveProgress, setLiveProgress] = useState<BatchProgress | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<ApiError | null>(null);
  const [pollNotice, setPollNotice] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const [verdictFilter, setVerdictFilter] = useState<VerdictFilter>('ALL');
  const [query, setQuery] = useState('');
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [videoFailed, setVideoFailed] = useState(false);

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    const controller = new AbortController();
    let failures = 0;

    const poll = async () => {
      try {
        const progress = await getProgress(batchId, controller.signal);
        if (cancelled) return;
        failures = 0;
        setPollNotice(null);
        setLiveProgress(progress);
        if (progress.status === 'PENDING' || progress.status === 'PROCESSING') {
          timer = window.setTimeout(() => void poll(), pollIntervalMs(progress.status) ?? 1000);
        } else {
          const data = await getResults(batchId, controller.signal);
          if (cancelled) return;
          setBatch(data.batch);
          setProducts(data.products);
          setLiveProgress(null);
        }
      } catch (err) {
        if (cancelled || isAbortError(err)) return;
        failures += 1;
        if (failures >= 5) {
          setPollNotice(
            'La mise à jour automatique est interrompue après plusieurs erreurs réseau. Utilisez « Rafraîchir ».',
          );
        } else {
          timer = window.setTimeout(() => void poll(), 2500);
        }
      }
    };

    const start = async () => {
      setError(null);
      setPollNotice(null);
      try {
        const data = await getResults(batchId, controller.signal);
        if (cancelled) return;
        setBatch(data.batch);
        setProducts(data.products);
        setLiveProgress(null);
        setLoading(false);
        setRefreshing(false);
        if (isActiveStatus(data.batch.status)) {
          timer = window.setTimeout(() => void poll(), 500);
        }
      } catch (err) {
        if (cancelled || isAbortError(err)) return;
        setError(toApiError(err));
        setLoading(false);
        setRefreshing(false);
      }
    };

    void start();

    return () => {
      cancelled = true;
      if (timer !== undefined) window.clearTimeout(timer);
      controller.abort();
    };
  }, [batchId, reloadKey]);

  const refresh = useCallback(() => {
    setRefreshing(true);
    setReloadKey((key) => key + 1);
  }, []);

  const view = useMemo(
    () => (batch ? mergeLiveProgress(batch, liveProgress) : null),
    [batch, liveProgress],
  );

  const counts = useMemo(() => countVerdicts(products), [products]);
  const visibleProducts = useMemo(
    () => filterProducts(products, { verdict: verdictFilter, query }),
    [products, verdictFilter, query],
  );
  const selected = useMemo(
    () => products.find((product) => product.id === selectedId) ?? null,
    [products, selectedId],
  );

  const videoUrl = assetUrl(view?.video_url ?? null);

  useEffect(() => {
    setVideoFailed(false);
  }, [videoUrl]);

  if (loading && !view) {
    return (
      <div className="page-stack">
        <LoadingPanel label={`Chargement de l’inspection #${batchId}…`} />
      </div>
    );
  }

  if (error && !view) {
    return (
      <div className="page-stack">
        <ErrorPanel
          error={error}
          title={`Impossible de charger l’inspection #${batchId}`}
          onRetry={refresh}
        />
      </div>
    );
  }

  if (!view) return null;

  const active = isActiveStatus(view.status);
  const completed = view.status === 'COMPLETED';
  const failed = view.status === 'FAILED';
  const duration = batchDurationSeconds(view);
  const progressTone = failed ? 'danger' : completed ? 'success' : 'info';
  const csvUrl = assetUrl(view.report_csv_url);
  const jsonUrl = assetUrl(view.report_json_url);

  const verdictFilters: Array<{ value: VerdictFilter; label: string; count: number; verdict?: Verdict }> = [
    { value: 'ALL', label: 'Tous', count: counts.total },
    { value: 'CONFORME', label: 'Conformes', count: counts.conforming, verdict: 'CONFORME' },
    { value: 'NON_CONFORME', label: 'Non conformes', count: counts.nonConforming, verdict: 'NON_CONFORME' },
    { value: 'A_VERIFIER', label: 'À vérifier', count: counts.toVerify, verdict: 'A_VERIFIER' },
  ];

  return (
    <div className="page-stack">
      <nav className="breadcrumb" aria-label="Fil d’Ariane">
        <a href="#/history">← Historique</a>
        <span aria-hidden="true">/</span>
        <span>Inspection #{view.id}</span>
      </nav>

      <header className="page-header inspection-header">
        <div>
          <p className="eyebrow">Inspection #{view.id}</p>
          <h1 className="inspection-header__title">{view.original_filename}</h1>
          <div className="inspection-header__meta">
            <StatusBadge status={view.status} />
            {view.is_mock ? <MockBadge /> : null}
            <span className="muted">Créée le {formatDateTime(view.created_at)}</span>
            {duration !== null ? (
              <span className="muted">Durée&nbsp;: {formatDuration(duration)}</span>
            ) : null}
          </div>
        </div>
        <div className="page-header__actions">
          <button type="button" className="btn btn--ghost" onClick={refresh} disabled={refreshing || active}>
            {refreshing ? 'Actualisation…' : 'Rafraîchir'}
          </button>
        </div>
      </header>

      {view.is_mock ? (
        <Notice tone="mock" title="Résultats simulés (SIMULATED)">
          Cette inspection a été analysée en mode simulation (GEMINI_MOCK_MODE=true)&nbsp;: les
          verdicts et scores affichés sont simulés et ne proviennent pas d’une analyse réelle de
          l’API Gemini.
        </Notice>
      ) : null}

      {active ? (
        <Notice tone="info" title="Inspection en cours">
          {view.stage === 'queued'
            ? 'La vidéo est en file d’attente. Le traitement démarre dès qu’un agent est disponible.'
            : view.stage === 'deciding'
              ? 'Tous les flacons ont été détectés&nbsp;: les décisions IA sont en cours.'
              : 'Analyse de la vidéo en cours (détection YOLOv8n, suivi ByteTrack et sélection des meilleurs crops).'}
        </Notice>
      ) : null}

      {pollNotice ? <Notice tone="warning">{pollNotice}</Notice> : null}
      {error && view ? (
        <Notice tone="warning" title="Dernière actualisation en échec">
          {error.message}
        </Notice>
      ) : null}
      {failed ? (
        <Notice tone="danger" title="L’inspection a échoué">
          <p>{view.error_message ?? 'Le traitement s’est interrompu sans message détaillé.'}</p>
          <p className="notice__meta">
            Les inspections interrompues par un redémarrage du serveur sont marquées en échec. Vous
            pouvez renvoyer la vidéo pour relancer une inspection.
          </p>
          <a className="btn btn--small btn--primary" href="#/upload">
            Relancer une inspection
          </a>
        </Notice>
      ) : null}

      <section className="card">
        <div className="progress-panel">
          <div className="progress-panel__top">
            <div>
              <h2>Progression</h2>
              <p className="muted">{STAGE_LABELS[view.stage]}</p>
            </div>
            <div className="progress-panel__percent">
              {formatPercent(view.progress_percent, 0)}
            </div>
          </div>

          {active ? <StageStepper stage={view.stage} /> : null}

          <ProgressBar
            value={view.progress_percent}
            tone={progressTone}
            animated={active}
            label="Progression de l’inspection"
          />

          <dl className="progress-stats">
            <div>
              <dt>Images analysées</dt>
              <dd>
                {formatInteger(view.processed_frames)}
                {view.total_frames > 0 ? ` / ${formatInteger(view.total_frames)}` : ''}
              </dd>
            </div>
            <div>
              <dt>Flacons détectés</dt>
              <dd>{formatInteger(view.total_products)}</dd>
            </div>
            <div>
              <dt>Flacons inspectés</dt>
              <dd>{formatInteger(view.inspected_products)}</dd>
            </div>
            <div>
              <dt>Étape</dt>
              <dd>{STAGE_LABELS[view.stage]}</dd>
            </div>
          </dl>
          {active ? (
            <p className="muted small">
              Le pourcentage est plafonné à 99 % pendant la phase de décision IA. Cette page
              s’actualise automatiquement.
            </p>
          ) : null}
        </div>
      </section>

      {completed ? (
        <section className="card">
          <div className="card__head">
            <h2>Vidéo annotée</h2>
            {videoUrl ? (
              <div className="card__head-actions">
                <a className="btn btn--small btn--ghost" href={videoUrl} target="_blank" rel="noreferrer">
                  Ouvrir dans un nouvel onglet
                </a>
                <a
                  className="btn btn--small btn--ghost"
                  href={videoUrl}
                  download={`batch_${String(view.id).padStart(4, '0')}_annotated.mp4`}
                >
                  Télécharger
                </a>
              </div>
            ) : null}
          </div>
          {videoUrl ? (
            videoFailed ? (
              <Notice tone="warning" title="Lecture intégrée indisponible dans ce navigateur">
                La vidéo annotée n’a pas pu être lue dans ce navigateur. Elle reste disponible
                dans un nouvel onglet ou en téléchargement.
                <a
                  className="btn btn--small btn--primary"
                  href={videoUrl}
                  target="_blank"
                  rel="noreferrer"
                >
                  Ouvrir la vidéo annotée
                </a>
              </Notice>
            ) : (
              <>
                <video
                  className="annotated-video"
                  controls
                  preload="metadata"
                  playsInline
                  src={videoUrl}
                  onError={() => setVideoFailed(true)}
                >
                  Votre navigateur ne prend pas en charge la lecture vidéo.
                </video>
                <p className="muted small">
                  Vidéo annotée MP4 (H.264)&nbsp;: zone d’inspection, boîtes de suivi des flacons et
                  compteurs. Utilisez les contrôles du lecteur pour lire ou vous déplacer dans la
                  timeline&nbsp;; le fichier reste téléchargeable.
                </p>
              </>
            )
          ) : (
            <p className="muted">La vidéo annotée n’est pas disponible pour cette inspection.</p>
          )}
        </section>
      ) : null}

      <section className="card results-card">
        <div className="card__head">
          <div>
            <h2>Résultats par flacon</h2>
            <p className="muted">
              {counts.total > 0
                ? `${counts.total} ${pluralize(counts.total, 'flacon')} inspecté${counts.total > 1 ? 's' : ''}`
                : 'Aucun flacon pour le moment'}
              {counts.total > 0
                ? ` — ${counts.conforming} conforme${counts.conforming > 1 ? 's' : ''}, ${counts.nonConforming} non conforme${counts.nonConforming > 1 ? 's' : ''}, ${counts.toVerify} à vérifier`
                : ''}
            </p>
          </div>
          {completed ? (
            <div className="report-actions">
              {csvUrl ? (
                <a className="btn btn--small btn--ghost" href={csvUrl}>
                  Rapport CSV
                </a>
              ) : null}
              {jsonUrl ? (
                <a className="btn btn--small btn--ghost" href={jsonUrl}>
                  Rapport JSON
                </a>
              ) : null}
            </div>
          ) : (
            <span className="muted small">Rapports CSV / JSON disponibles une fois l’inspection terminée.</span>
          )}
        </div>

        {counts.total > 0 ? (
          <div className="verdict-summary">
            <div className="results-toolbar">
              <div className="filter-chips" role="group" aria-label="Filtrer par verdict">
                {verdictFilters.map((item) => (
                  <button
                    key={item.value}
                    type="button"
                    className={classNames(
                      'filter-chip',
                      verdictFilter === item.value && 'filter-chip--active',
                    )}
                    aria-pressed={verdictFilter === item.value}
                    onClick={() => setVerdictFilter(item.value)}
                  >
                    {item.label} <span className="filter-chip__count">{item.count}</span>
                  </button>
                ))}
              </div>
              <input
                type="search"
                className="search-input"
                placeholder="Rechercher (#piste, défaut, motif)…"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                aria-label="Rechercher un flacon"
              />
            </div>
          </div>
        ) : null}

        {counts.total === 0 ? (
          active ? (
            <p className="muted">
              Les flacons apparaîtront ici au fur et à mesure de leur inspection.
            </p>
          ) : completed ? (
            <EmptyPanel title="Aucun flacon détecté">
              Aucun flacon n’a pu être suivi et inspecté dans cette vidéo. Vérifiez que les flacons
              traversent la zone d’inspection définie et que la vidéo est suffisamment nette.
            </EmptyPanel>
          ) : (
            <p className="muted">Aucun résultat à afficher.</p>
          )
        ) : visibleProducts.length === 0 ? (
          <div className="empty-inline">
            <p>Aucun flacon ne correspond aux filtres sélectionnés.</p>
            <button
              type="button"
              className="btn btn--small btn--ghost"
              onClick={() => {
                setVerdictFilter('ALL');
                setQuery('');
              }}
            >
              Réinitialiser les filtres
            </button>
          </div>
        ) : (
          <div className="products-grid">
            {visibleProducts.map((product) => (
              <ProductCard
                key={product.id}
                product={product}
                thresholds={thresholds}
                onOpen={(item) => setSelectedId(item.id)}
              />
            ))}
          </div>
        )}
      </section>

      <ProductDetail
        product={selected}
        thresholds={thresholds}
        onClose={() => setSelectedId(null)}
      />
    </div>
  );
}
