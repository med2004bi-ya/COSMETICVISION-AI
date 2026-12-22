import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { assetUrl, isAbortError, toApiError, type ApiError } from '../../api/client';
import {
  cancelLimeJob,
  getLimeExplanation,
  getLimeJob,
  getLimeStatus,
  startLimeJob,
} from '../../api/endpoints';
import type {
  LimeDefaults,
  LimeExplanation,
  LimeExplanationSummary,
  LimeJob,
  LimeStatusResponse,
} from '../../api/types';
import { classNames, formatDateTime, formatInteger } from '../../lib/format';
import {
  LIME_CACHE_NOTE,
  formatContributionPoints,
  formatLimeDuration,
  formatLimeProgress,
  formatR2,
  formatScorePoints,
  isLiveLimeExplanation,
  limeCriterionLabel,
  limeDirectionLabel,
  limeErrorLabel,
  limeJobStatusLabel,
  limePhaseLabel,
  limeUiCriteria,
} from '../../lib/lime';
import { Notice, Spinner } from '../States';
import { LimeContributionsTable, LimeInfluentialRegions } from './LimeInfluentialRegions';
import { LimeSummary } from './LimeSummary';
import { LimeTechnicalDetails } from './LimeTechnicalDetails';
import { LimeVisualizations } from './LimeVisualizations';
import type { LimePanelProps } from './lime.types';

type LimeLoadState =
  | { status: 'loading' }
  | { status: 'ready'; data: LimeStatusResponse }
  | { status: 'error'; error: ApiError };

interface LimeFormState {
  perturbations: string;
  superpixels: string;
  seed: string;
  force: boolean;
}

interface LimeBounds {
  pertMin: number;
  pertMax: number;
  supMin: number;
  supMax: number;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function boundsFromDefaults(defaults: LimeDefaults): LimeBounds {
  // Prototype target: 30–50 perturbations when the backend configuration allows it.
  const preferredMin = Math.max(30, defaults.min_perturbations);
  const preferredMax = Math.min(50, defaults.max_perturbations);
  const usePrototypeRange = preferredMin <= preferredMax;
  return {
    pertMin: usePrototypeRange ? preferredMin : defaults.min_perturbations,
    pertMax: usePrototypeRange ? preferredMax : defaults.max_perturbations,
    supMin: defaults.min_superpixels,
    supMax: defaults.max_superpixels,
  };
}

function initialForm(defaults: LimeDefaults, bounds: LimeBounds): LimeFormState {
  return {
    perturbations: String(
      clamp(defaults.default_perturbations, bounds.pertMin, bounds.pertMax),
    ),
    superpixels: String(
      clamp(defaults.default_superpixels, bounds.supMin, bounds.supMax),
    ),
    seed: String(defaults.default_seed),
    force: false,
  };
}

function parseIntegerField(value: string): number | null {
  const trimmed = value.trim();
  if (!/^\d+$/.test(trimmed)) return null;
  const parsed = Number(trimmed);
  return Number.isSafeInteger(parsed) ? parsed : null;
}

export function LimePanel({ batchId, trackId }: LimePanelProps) {
  const [state, setState] = useState<LimeLoadState>({ status: 'loading' });
  const [reloadKey, setReloadKey] = useState(0);
  const [refreshToken, setRefreshToken] = useState(0);
  const [selectedCriterion, setSelectedCriterion] = useState('scratches_cracks');
  const [explanation, setExplanation] = useState<LimeExplanation | null>(null);
  const [job, setJob] = useState<LimeJob | null>(null);
  const [form, setForm] = useState<LimeFormState>({
    perturbations: '40',
    superpixels: '8',
    seed: '42',
    force: false,
  });
  const [formError, setFormError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<ApiError | null>(null);
  const [starting, setStarting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [lastCached, setLastCached] = useState(false);
  const initializedProductRef = useRef<string | null>(null);

  const productKey = `${batchId}:${trackId}`;

  // Reset all product-scoped UI state when the selected product changes.
  useEffect(() => {
    initializedProductRef.current = null;
    setState({ status: 'loading' });
    setSelectedCriterion('scratches_cracks');
    setExplanation(null);
    setJob(null);
    setFormError(null);
    setActionError(null);
    setStarting(false);
    setCancelling(false);
    setLastCached(false);
  }, [productKey]);

  // Load availability, cached explanations and any active job.
  useEffect(() => {
    const controller = new AbortController();
    let active = true;

    const load = async () => {
      try {
        const data = await getLimeStatus(batchId, trackId, controller.signal);
        if (!active) return;
        setState({ status: 'ready', data });
        if (initializedProductRef.current !== productKey) {
          initializedProductRef.current = productKey;
          setForm(initialForm(data.defaults, boundsFromDefaults(data.defaults)));
          setFormError(null);
        }
        const criteria = limeUiCriteria(data.ui_criteria);
        setSelectedCriterion((previous) => {
          if (
            data.active_job &&
            criteria.includes(data.active_job.criterion)
          ) {
            return data.active_job.criterion;
          }
          return criteria.includes(previous)
            ? previous
            : (criteria[0] ?? 'scratches_cracks');
        });
        setJob((previous) => {
          if (data.active_job) return data.active_job;
          if (previous && previous.status !== 'queued' && previous.status !== 'running') {
            return previous;
          }
          return null;
        });
      } catch (error) {
        if (isAbortError(error) || !active) return;
        setState((previous) =>
          previous.status === 'ready'
            ? previous
            : { status: 'error', error: toApiError(error) },
        );
      }
    };

    void load();
    return () => {
      active = false;
      controller.abort();
    };
  }, [batchId, trackId, productKey, reloadKey, refreshToken]);

  // Load the persisted explanation of the selected criterion only.
  useEffect(() => {
    if (state.status !== 'ready') return;
    const summary = state.data.explanations.find(
      (item) => item.criterion === selectedCriterion,
    );
    if (!summary) {
      setExplanation(null);
      return;
    }
    const controller = new AbortController();
    let active = true;
    setExplanation((previous) =>
      previous && previous.criterion === selectedCriterion ? previous : null,
    );
    getLimeExplanation(batchId, trackId, selectedCriterion, controller.signal)
      .then((full) => {
        if (active) setExplanation(full);
      })
      .catch((error) => {
        if (!isAbortError(error) && active) {
          setActionError(toApiError(error));
        }
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [batchId, trackId, selectedCriterion, state, refreshToken]);

  const isJobActive = job !== null && (job.status === 'queued' || job.status === 'running');

  const criteriaList = useMemo(
    () => limeUiCriteria(state.status === 'ready' ? state.data.ui_criteria : null),
    [state],
  );
  const summariesByCriterion = useMemo(() => {
    const map = new Map<string, LimeExplanationSummary>();
    if (state.status === 'ready') {
      for (const item of state.data.explanations) {
        if (!map.has(item.criterion)) map.set(item.criterion, item);
      }
    }
    return map;
  }, [state]);
  const storedScores: Record<string, number> =
    state.status === 'ready' ? state.data.stored_scores : {};
  const selectedCriterionLabel = limeCriterionLabel(selectedCriterion);

  // Poll the active job until it completes, fails or is cancelled.
  useEffect(() => {
    if (!job || (job.status !== 'queued' && job.status !== 'running')) return;
    const jobId = job.job_id;
    let cancelled = false;
    let timer: number | undefined;
    const controller = new AbortController();

    const poll = async () => {
      try {
        const updated = await getLimeJob(batchId, trackId, jobId, controller.signal);
        if (cancelled) return;
        if (updated.status === 'completed') {
          let finalExplanation = updated.explanation;
          if (!finalExplanation) {
            try {
              finalExplanation = await getLimeExplanation(batchId, trackId, updated.criterion);
            } catch (error) {
              if (!isAbortError(error) && !cancelled) {
                setActionError(toApiError(error));
              }
            }
          }
          if (cancelled) return;
          setSelectedCriterion(updated.criterion);
          if (finalExplanation) setExplanation(finalExplanation);
          setJob(updated);
          setRefreshToken((token) => token + 1);
          return;
        }
        if (updated.status === 'failed' || updated.status === 'cancelled') {
          setJob(updated);
          setRefreshToken((token) => token + 1);
          return;
        }
        setJob(updated);
        timer = window.setTimeout(() => void poll(), 800);
      } catch (error) {
        if (isAbortError(error) || cancelled) return;
        setActionError(toApiError(error));
      }
    };

    timer = window.setTimeout(() => void poll(), 500);
    return () => {
      cancelled = true;
      controller.abort();
      if (timer !== undefined) window.clearTimeout(timer);
    };
    // Only job identity/status control the polling lifecycle; progress updates
    // must not restart the timer.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [batchId, trackId, job?.job_id, job?.status]);

  const bounds = useMemo(() => {
    if (state.status !== 'ready') {
      return { pertMin: 30, pertMax: 50, supMin: 4, supMax: 20 };
    }
    return boundsFromDefaults(state.data.defaults);
  }, [state]);

  const handleStart = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (state.status !== 'ready' || !state.data.available) return;
    const perturbations = parseIntegerField(form.perturbations);
    const superpixels = parseIntegerField(form.superpixels);
    const seed = parseIntegerField(form.seed);
    if (perturbations === null || perturbations < bounds.pertMin || perturbations > bounds.pertMax) {
      setFormError(
        `Le nombre d’images perturbées doit être un entier entre ${bounds.pertMin} et ${bounds.pertMax}.`,
      );
      return;
    }
    if (superpixels === null || superpixels < bounds.supMin || superpixels > bounds.supMax) {
      setFormError(
        `Le nombre de superpixels doit être un entier entre ${bounds.supMin} et ${bounds.supMax}.`,
      );
      return;
    }
    if (seed === null || seed > 2_147_483_647) {
      setFormError('La graine doit être un entier entre 0 et 2 147 483 647.');
      return;
    }
    setFormError(null);
    setActionError(null);
    setLastCached(false);
    setStarting(true);
    try {
      const response = await startLimeJob(batchId, trackId, {
        criterion: selectedCriterion,
        num_perturbations: perturbations,
        num_superpixels: superpixels,
        seed,
        force: form.force,
      });
      if (response.explanation) {
        setExplanation(response.explanation);
        setLastCached(response.cached);
      }
      setJob(response.job);
      setRefreshToken((token) => token + 1);
    } catch (error) {
      setActionError(toApiError(error));
    } finally {
      setStarting(false);
    }
  };

  const handleCancel = async () => {
    if (!job) return;
    setCancelling(true);
    setActionError(null);
    try {
      const updated = await cancelLimeJob(batchId, trackId, job.job_id);
      setJob(updated);
    } catch (error) {
      setActionError(toApiError(error));
    } finally {
      setCancelling(false);
    }
  };

  return (
    <section className="xai-section lime-panel" aria-labelledby="lime-title">
      <div className="lime-head">
        <div>
          <p className="eyebrow">XAI locale à la demande</p>
          <h3 id="lime-title">Comprendre pourquoi ce produit a reçu ce score</h3>
          <p className="detail-section__hint">
            Critère étudié&nbsp;: <strong>«&nbsp;{selectedCriterionLabel}&nbsp;»</strong>. Le crop
            est segmenté en superpixels, puis des combinaisons de superpixels visibles ou masqués
            sont renvoyées à Gemini avec la formulation exacte de l’inspection. Une régression locale
            relie les perturbations au score cible pour estimer la contribution de chaque zone. Ce
            calcul n’est lancé que sur demande, jamais automatiquement pendant l’inspection.
          </p>
        </div>
      </div>

      {state.status === 'loading' ? (
        <div className="lime-state">
          <Spinner label="Vérification de la disponibilité LIME…" />
        </div>
      ) : state.status === 'error' ? (
        <Notice tone="danger" title="Impossible de charger l’état LIME">
          <p>{state.error.message}</p>
          <p className="notice__meta">
            Code&nbsp;: <code>{state.error.code}</code>
            {state.error.status > 0 ? (
              <>
                {' '}
                · HTTP <code>{state.error.status}</code>
              </>
            ) : null}
          </p>
          <button
            type="button"
            className="btn btn--small btn--primary"
            onClick={() => setReloadKey((key) => key + 1)}
          >
            Réessayer
          </button>
        </Notice>
      ) : (
        <>
          {!state.data.available ? (
            <Notice tone="warning" title="Explication LIME indisponible pour ce flacon">
              <p>
                {limeErrorLabel(
                  state.data.reason ?? 'lime_unavailable',
                  state.data.message,
                )}
              </p>
              <p className="notice__meta">
                Mode Gemini effectif&nbsp;: {state.data.gemini_mode} · Modèle&nbsp;:{' '}
                {state.data.gemini_model}. Aucune explication simulée n’est générée.
              </p>
            </Notice>
          ) : (
            <>
              <div className="lime-criteria-block">
                <h4 className="xai-subtitle">Critère à expliquer</h4>
                <p className="detail-section__hint">
                  Chaque critère dispose de sa propre régression locale, de ses contributions et de
                  sa carte LIME. Le voisinage Gemini est partagé entre critères pour un même crop et
                  les mêmes paramètres.
                </p>
                <div
                  className="lime-criteria"
                  role="group"
                  aria-label="Critères disponibles pour l’explication LIME"
                >
                  {criteriaList.map((criterion) => {
                    const summary = summariesByCriterion.get(criterion);
                    const stored = storedScores[criterion];
                    const activeForCriterion =
                      job !== null && isJobActive && job.criterion === criterion;
                    const statusLabel = activeForCriterion
                      ? limeJobStatusLabel(job.status)
                      : summary
                        ? 'Explication disponible'
                        : 'Non généré';
                    return (
                      <button
                        key={criterion}
                        type="button"
                        className={classNames(
                          'lime-criterion',
                          criterion === selectedCriterion && 'lime-criterion--active',
                        )}
                        aria-pressed={criterion === selectedCriterion}
                        onClick={() => {
                          setSelectedCriterion(criterion);
                          setLastCached(false);
                          setFormError(null);
                        }}
                      >
                        <strong className="lime-criterion__label">
                          {limeCriterionLabel(criterion)}
                        </strong>
                        <span className="lime-criterion__score">
                          Score Gemini original :{' '}
                          {stored !== undefined
                            ? formatScorePoints(stored * 100)
                            : 'indisponible'}
                        </span>
                        <span
                          className={classNames(
                            'chip',
                            summary ? 'xai-flag--on' : 'xai-flag--off',
                          )}
                        >
                          {statusLabel}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
              <form className="lime-controls" onSubmit={(event) => void handleStart(event)}>
                <div className="lime-controls__grid">
                <label className="lime-field">
                  <span>Images perturbées</span>
                  <input
                    type="number"
                    inputMode="numeric"
                    min={bounds.pertMin}
                    max={bounds.pertMax}
                    step={1}
                    value={form.perturbations}
                    onChange={(event) =>
                      setForm((current) => ({ ...current, perturbations: event.target.value }))
                    }
                    disabled={isJobActive || starting}
                  />
                  <small>
                    Entre {bounds.pertMin} et {bounds.pertMax} (prototype&nbsp;: 30–50). Repère
                    indicatif du projet&nbsp;: minimum technique 20, valeur recommandée 40. Chaque
                    image unique déclenche un appel Gemini évaluant les 7 questions.
                  </small>
                </label>
                <label className="lime-field">
                  <span>Superpixels</span>
                  <input
                    type="number"
                    inputMode="numeric"
                    min={bounds.supMin}
                    max={bounds.supMax}
                    step={1}
                    value={form.superpixels}
                    onChange={(event) =>
                      setForm((current) => ({ ...current, superpixels: event.target.value }))
                    }
                    disabled={isJobActive || starting}
                  />
                  <small>
                    Entre {bounds.supMin} et {bounds.supMax}. Repère indicatif du projet&nbsp;:
                    minimum technique 4, plage recommandée 8 à 12. La segmentation SLIC réelle peut
                    produire moins de régions que demandé sur un crop peu texturé.
                  </small>
                </label>
                <label className="lime-field">
                  <span>Graine aléatoire</span>
                  <input
                    type="number"
                    inputMode="numeric"
                    min={0}
                    max={2_147_483_647}
                    step={1}
                    value={form.seed}
                    onChange={(event) =>
                      setForm((current) => ({ ...current, seed: event.target.value }))
                    }
                    disabled={isJobActive || starting}
                  />
                  <small>Rend l’échantillonnage des masques reproductible.</small>
                </label>
              </div>
              <label className="lime-checkbox">
                <input
                  type="checkbox"
                  checked={form.force}
                  onChange={(event) =>
                    setForm((current) => ({ ...current, force: event.target.checked }))
                  }
                  disabled={isJobActive || starting}
                />
                <span>
                  Forcer un nouveau calcul (ignorer un résultat déjà enregistré pour ces paramètres)
                </span>
              </label>
              {formError ? (
                <p className="lime-form-error" role="alert">
                  {formError}
                </p>
              ) : null}
              <div className="lime-actions">
                <button
                  type="submit"
                  className="btn btn--primary"
                  disabled={isJobActive || starting || !state.data.available}
                >
                  {starting
                    ? 'Démarrage du calcul…'
                    : explanation && explanation.criterion === selectedCriterion
                      ? 'Relancer l’explication LIME'
                      : 'Générer l’explication LIME'}
                </button>
                <span className="muted small">
                  Au plus {bounds.pertMax + 2} appels Gemini par explication complète (images
                  uniques et contrôles). Les résultats déjà obtenus sont mis en cache.
                </span>
              </div>
            </form>
            </>
          )}

          {lastCached ? (
            <Notice tone="success" title="Résultat LIME réutilisé depuis le cache">
              Aucun nouvel appel Gemini n’a été nécessaire pour cette explication.
            </Notice>
          ) : null}

          {job && isJobActive ? (
            <div className="lime-progress" role="status" aria-live="polite">
              <div className="lime-progress__head">
                <strong>
                  {limeJobStatusLabel(job.status)} — {limePhaseLabel(job.phase)} ·{' '}
                  {limeCriterionLabel(job.criterion)}
                </strong>
                <span>{formatLimeProgress(job.completed, job.total, job.progress_percent)}</span>
              </div>
              <div className="lime-progress__bar" aria-hidden="true">
                <span
                  style={{
                    width: `${Math.min(100, Math.max(0, job.progress_percent))}%`,
                  }}
                />
              </div>
              <div className="lime-progress__actions">
                <button
                  type="button"
                  className="btn btn--small btn--ghost"
                  onClick={() => void handleCancel()}
                  disabled={cancelling}
                >
                  {cancelling ? 'Annulation demandée…' : 'Annuler le calcul'}
                </button>
                <span className="muted small">
                  L’annulation est coopérative&nbsp;: l’appel Gemini en cours se termine, puis les
                  appels déjà réussis restent en cache pour une reprise.
                </span>
              </div>
            </div>
          ) : null}

          {job && job.status === 'cancelled' ? (
            <Notice tone="warning" title="Calcul LIME annulé">
              <p>{limeErrorLabel(job.error?.code ?? 'cancelled', job.error?.message)}</p>
              <p className="notice__meta">{LIME_CACHE_NOTE}</p>
            </Notice>
          ) : null}

          {job && job.status === 'failed' ? (
            <Notice tone="danger" title="Échec du calcul LIME">
              <p>
                {limeErrorLabel(
                  job.error?.code ?? 'lime_error',
                  job.error?.message,
                )}
              </p>
              <p className="notice__meta">{LIME_CACHE_NOTE}</p>
            </Notice>
          ) : null}

          {actionError ? (
            <Notice tone="danger" title="Action LIME impossible">
              <p>{limeErrorLabel(actionError.code, actionError.message)}</p>
              <p className="notice__meta">
                Code&nbsp;: <code>{actionError.code}</code>
                {actionError.status > 0 ? (
                  <>
                    {' '}
                    · HTTP <code>{actionError.status}</code>
                  </>
                ) : null}
              </p>
            </Notice>
          ) : null}

          {explanation && explanation.criterion === selectedCriterion ? (
            <div className="lime-result">
              <div className="lime-badges">
                <span className="chip">{explanation.criterion_label}</span>
                <span
                  className={classNames(
                    'chip',
                    isLiveLimeExplanation(explanation) ? 'xai-flag--on' : 'xai-flag--off',
                  )}
                >
                  {isLiveLimeExplanation(explanation)
                    ? 'Gemini live — scores réels'
                    : 'Mode Gemini non live'}
                </span>
                <span className="chip">
                  {formatInteger(explanation.parameters.num_perturbations)} perturbations demandées
                </span>
                <span className="chip">
                  {formatInteger(explanation.perturbation_summary.actual_superpixels)} superpixel(s)
                  réel(s)
                </span>
                <span className="chip">
                  {formatInteger(explanation.perturbation_summary.api_calls_successful)} appel(s)
                  Gemini
                </span>
                <span className="chip">R² local {formatR2(explanation.local_model_r2)}</span>
                <span className="chip">Créée le {formatDateTime(explanation.created_at)}</span>
              </div>
              {!isLiveLimeExplanation(explanation) ? (
                <Notice tone="warning" title="Explication non issue d’un mode Gemini live">
                  Cette explication ne doit pas être interprétée comme provenant de vrais scores
                  Gemini.
                </Notice>
              ) : null}
              <LimeSummary explanation={explanation} />
              <LimeInfluentialRegions explanation={explanation} />
              <LimeVisualizations explanation={explanation} trackId={trackId} />
              <LimeContributionsTable explanation={explanation} />
              <LimeTechnicalDetails explanation={explanation} />
            </div>
          ) : (
            <p className="muted lime-empty">
              {state.data.available
                ? `Aucune explication LIME enregistrée pour « ${selectedCriterionLabel} ». Lancez le calcul pour obtenir la contribution locale des zones à ce score.`
                : 'Aucune explication LIME réelle n’est enregistrée pour ce flacon.'}
            </p>
          )}

          {state.data.available || state.data.explanations.length > 0 ? (
            <LimeComparison
              criteria={criteriaList}
              summaries={summariesByCriterion}
              storedScores={storedScores}
              selectedCriterion={selectedCriterion}
              activeJob={job && isJobActive ? job : null}
              onSelect={(criterion) => {
                setSelectedCriterion(criterion);
                setLastCached(false);
                setFormError(null);
              }}
            />
          ) : null}

          {state.data.explanations.length > 0 ? (
            <details className="lime-details">
              <summary>
                Explications LIME enregistrées ({state.data.explanations.length})
              </summary>
              <ul className="lime-history">
                {state.data.explanations.map((item) => (
                  <li key={item.id}>
                    <strong>{item.criterion_label}</strong> · {formatDateTime(item.created_at)} ·
                    R² {formatR2(item.local_model_r2)} ·{' '}
                    {formatInteger(item.api_calls_successful)} appel(s) Gemini ·{' '}
                    {formatLimeDuration(item.duration_ms)}{' '}
                    <button
                      type="button"
                      className="btn btn--small btn--ghost"
                      onClick={() => setSelectedCriterion(item.criterion)}
                    >
                      Voir
                    </button>
                  </li>
                ))}
              </ul>
            </details>
          ) : null}
        </>
      )}
    </section>
  );
}

function LimeComparison({
  criteria,
  summaries,
  storedScores,
  selectedCriterion,
  activeJob,
  onSelect,
}: {
  criteria: string[];
  summaries: Map<string, LimeExplanationSummary>;
  storedScores: Record<string, number>;
  selectedCriterion: string;
  activeJob: LimeJob | null;
  onSelect: (criterion: string) => void;
}) {
  return (
    <section className="lime-comparison" aria-labelledby="lime-comparison-title">
      <h4 id="lime-comparison-title" className="xai-subtitle">
        Vue comparative des critères
      </h4>
      <p className="detail-section__hint">
        Chaque carte affiche le score Gemini original, l’explication persistée et sa propre carte
        LIME. Une carte n’est jamais réutilisée pour un autre critère.
      </p>
      <div className="lime-comparison__grid">
        {criteria.map((criterion) => {
          const summary = summaries.get(criterion);
          const stored = storedScores[criterion];
          const label = limeCriterionLabel(criterion);
          const activeStatus =
            activeJob !== null && activeJob.criterion === criterion
              ? limeJobStatusLabel(activeJob.status)
              : null;
          const heatmapUrl = summary?.heatmap_url ? assetUrl(summary.heatmap_url) : null;
          return (
            <article
              key={criterion}
              className={classNames(
                'lime-comparison__card',
                criterion === selectedCriterion && 'lime-comparison__card--active',
              )}
            >
              <button
                type="button"
                className="lime-comparison__select"
                aria-pressed={criterion === selectedCriterion}
                onClick={() => onSelect(criterion)}
              >
                <strong>{label}</strong>
              </button>
              <div className="lime-comparison__thumb">
                {heatmapUrl ? (
                  <img src={heatmapUrl} alt={`Carte LIME — ${label}`} loading="lazy" />
                ) : (
                  <span className="muted small">Aucune carte LIME générée</span>
                )}
              </div>
              <dl className="lime-comparison__meta">
                <div>
                  <dt>Score Gemini original</dt>
                  <dd>
                    {stored !== undefined ? formatScorePoints(stored * 100) : 'indisponible'}
                  </dd>
                </div>
                <div>
                  <dt>Statut</dt>
                  <dd>
                    {activeStatus
                      ? `${activeStatus}…`
                      : summary
                        ? summary.is_live
                          ? 'Explication disponible — Gemini live'
                          : 'Explication disponible — non live'
                        : 'Non généré'}
                  </dd>
                </div>
                {summary ? (
                  <>
                    <div>
                      <dt>Score recalculé</dt>
                      <dd>{formatScorePoints(summary.reference_score_points)}</dd>
                    </div>
                    <div>
                      <dt>R² local</dt>
                      <dd>{formatR2(summary.local_model_r2)}</dd>
                    </div>
                    <div>
                      <dt>Région principale</dt>
                      <dd>
                        {summary.top_region_superpixel_id !== null
                          ? `superpixel ${summary.top_region_superpixel_id}${
                              summary.top_region_direction
                                ? ` · ${limeDirectionLabel(summary.top_region_direction)}`
                                : ''
                            }${
                              summary.top_region_contribution_points !== null
                                ? ` · ${formatContributionPoints(summary.top_region_contribution_points)}`
                                : ''
                            }`
                          : '—'}
                      </dd>
                    </div>
                    <div>
                      <dt>Appels Gemini</dt>
                      <dd>{formatInteger(summary.api_calls_successful)}</dd>
                    </div>
                    <div>
                      <dt>Durée</dt>
                      <dd>{formatLimeDuration(summary.duration_ms)}</dd>
                    </div>
                    <div>
                      <dt>Créée le</dt>
                      <dd>{formatDateTime(summary.created_at)}</dd>
                    </div>
                  </>
                ) : null}
              </dl>
            </article>
          );
        })}
      </div>
    </section>
  );
}
