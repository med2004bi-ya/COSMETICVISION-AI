import { useEffect, useMemo, useState, type FormEvent } from 'react';
import { toApiError, type ApiError } from '../api/client';
import { updateSettings } from '../api/endpoints';
import type { SettingsResponse } from '../api/types';
import { ModeBadge } from '../components/Badges';
import { ErrorPanel, LoadingPanel, Notice, Spinner } from '../components/States';
import { formatPercent } from '../lib/format';
import {
  THRESHOLD_FIELDS,
  buildSettingsUpdate,
  formatThresholdInput,
  hasChanges,
  toDraft,
  validateThresholdDraft,
  type ThresholdDraft,
  type ThresholdValues,
} from '../lib/thresholds';
import { useAppContext } from '../state/AppContext';

interface Feedback {
  tone: 'success' | 'danger';
  title: string;
  message: string;
}

function thresholdValues(settings: SettingsResponse): ThresholdValues {
  return {
    defect_non_conforme_threshold: settings.defect_non_conforme_threshold,
    defect_verifier_threshold: settings.defect_verifier_threshold,
    clarity_insufficient_threshold: settings.clarity_insufficient_threshold,
  };
}

function ThresholdField({
  id,
  label,
  help,
  value,
  defaultValue,
  error,
  disabled,
  onChange,
}: {
  id: string;
  label: string;
  help: string;
  value: string;
  defaultValue: number;
  error?: string;
  disabled: boolean;
  onChange: (value: string) => void;
}) {
  return (
    <div className={`threshold-field ${error ? 'threshold-field--error' : ''}`}>
      <label className="threshold-field__label" htmlFor={id}>
        {label}
      </label>
      <div className="threshold-field__row">
        <input
          id={id}
          className="threshold-field__input"
          type="text"
          inputMode="decimal"
          autoComplete="off"
          spellCheck={false}
          value={value}
          onChange={(event) => onChange(event.target.value)}
          disabled={disabled}
          aria-invalid={error ? true : undefined}
          aria-describedby={`${id}-help${error ? ` ${id}-error` : ''}`}
        />
        <span className="threshold-field__default">
          Défaut backend&nbsp;: <strong>{formatThresholdInput(defaultValue).replace('.', ',')}</strong>
        </span>
      </div>
      <p id={`${id}-help`} className="threshold-field__help">
        {help}
      </p>
      {error ? (
        <p id={`${id}-error`} className="threshold-field__error" role="alert">
          {error}
        </p>
      ) : null}
    </div>
  );
}

export function SettingsPage() {
  const {
    settings,
    settingsLoading,
    settingsError,
    refreshSettings,
    applySettings,
  } = useAppContext();

  const [draft, setDraft] = useState<ThresholdDraft | null>(null);
  const [saving, setSaving] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [feedback, setFeedback] = useState<Feedback | null>(null);
  const [serverError, setServerError] = useState<ApiError | null>(null);

  useEffect(() => {
    if (settings) setDraft(toDraft(thresholdValues(settings)));
  }, [settings]);

  const validation = useMemo(
    () => (draft ? validateThresholdDraft(draft) : { errors: {}, values: null }),
    [draft],
  );
  const current = useMemo(
    () => (settings ? thresholdValues(settings) : null),
    [settings],
  );
  const changed = Boolean(
    settings && current && validation.values && hasChanges(current, validation.values),
  );
  const busy = saving || resetting;

  if (settingsLoading && !settings) {
    return (
      <div className="page-stack">
        <LoadingPanel label="Chargement des paramètres…" />
      </div>
    );
  }

  if (settingsError && !settings) {
    return (
      <div className="page-stack">
        <ErrorPanel
          error={settingsError}
          title="Impossible de charger les paramètres"
          onRetry={() => void refreshSettings()}
        />
      </div>
    );
  }

  if (!settings || !current) return null;

  const defaults = settings.default_thresholds;

  const updateDraft = (key: keyof ThresholdValues, value: string) => {
    setDraft((previous) => (previous ? { ...previous, [key]: value } : previous));
    setFeedback(null);
    setServerError(null);
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!draft || !validation.values || busy) return;
    const payload = buildSettingsUpdate(current, validation.values);
    if (Object.keys(payload).length === 0) return;
    setSaving(true);
    setFeedback(null);
    setServerError(null);
    try {
      const updated = await updateSettings(payload);
      applySettings(updated);
      setFeedback({
        tone: 'success',
        title: 'Seuils enregistrés',
        message:
          'Les nouveaux seuils s’appliquent aux prochaines inspections. Les lots déjà analysés ne sont pas réévalués.',
      });
    } catch (error) {
      const apiError = toApiError(error);
      setServerError(apiError);
    } finally {
      setSaving(false);
    }
  };

  const handleReset = async () => {
    if (busy) return;
    setResetting(true);
    setFeedback(null);
    setServerError(null);
    try {
      const updated = await updateSettings({ reset: true });
      applySettings(updated);
      setFeedback({
        tone: 'success',
        title: 'Seuils réinitialisés',
        message: 'Les seuils par défaut du backend sont de nouveau appliqués.',
      });
    } catch (error) {
      setServerError(toApiError(error));
    } finally {
      setResetting(false);
    }
  };

  return (
    <div className="page-stack">
      <header className="page-header">
        <div>
          <p className="eyebrow">Paramètres</p>
          <h1>Seuils de décision &amp; configuration</h1>
          <p className="page-header__subtitle">
            Ajustez les seuils qui transforment les probabilités Gemini en verdicts{' '}
            <strong>CONFORME</strong>, <strong>NON_CONFORME</strong> ou <strong>A_VERIFIER</strong>.
            Seuls ces trois seuils sont modifiables depuis l’interface.
          </p>
        </div>
        <div className="page-header__actions">
          <button
            type="button"
            className="btn btn--ghost"
            onClick={() => void refreshSettings()}
            disabled={busy}
          >
            Recharger
          </button>
        </div>
      </header>

      {settings.gemini.mode === 'mock' ? (
        <Notice tone="mock" title="Mode simulation actif">
          Les inspections en cours produisent des résultats simulés (SIMULÉ), indépendamment des
          seuils.
        </Notice>
      ) : null}
      {settings.gemini.mode === 'unconfigured' ? (
        <Notice tone="warning" title="Analyse Gemini non configurée">
          Aucune clé API n’est configurée côté backend&nbsp;: les flacons seront classés{' '}
          <strong>A_VERIFIER</strong> par repli sécurisé tant que la clé n’est pas ajoutée dans{' '}
          <code>backend/.env</code>.
        </Notice>
      ) : null}

      {feedback ? (
        <Notice tone={feedback.tone} title={feedback.title}>
          {feedback.message}
        </Notice>
      ) : null}
      {serverError ? (
        <Notice tone="danger" title="Modification refusée">
          <p>{serverError.message}</p>
          <p className="notice__meta">
            Code&nbsp;: <code>{serverError.code}</code>
            {serverError.status > 0 ? (
              <>
                {' '}
                · HTTP <code>{serverError.status}</code>
              </>
            ) : null}
          </p>
        </Notice>
      ) : null}

      <div className="settings-grid">
        <section className="card settings-card settings-card--form">
          <div className="card__head">
            <div>
              <h2>Seuils de décision</h2>
              <p className="muted">
                Valeurs comprises entre 0 et 1. Le seuil de vérification ne peut pas dépasser le
                seuil de non-conformité.
              </p>
            </div>
            <span
              className={`chip ${settings.thresholds_overridden ? 'chip--tag-info' : ''}`}
              title="Les seuils personnalisés sont persistés dans STORAGE_DIR/runtime_settings.json"
            >
              {settings.thresholds_overridden ? 'Seuils personnalisés' : 'Valeurs par défaut'}
            </span>
          </div>

          {draft ? (
            <form className="settings-form" onSubmit={handleSubmit} noValidate>
              {THRESHOLD_FIELDS.map((field) => (
                <ThresholdField
                  key={field.key}
                  id={`threshold-${field.key}`}
                  label={field.label}
                  help={field.help}
                  value={draft[field.key]}
                  defaultValue={defaults[field.key] ?? current[field.key]}
                  error={validation.errors[field.key]}
                  disabled={busy}
                  onChange={(value) => updateDraft(field.key, value)}
                />
              ))}

              <div className="threshold-explain">
                <h3>Comment le verdict est prononcé</h3>
                <ul>
                  <li>
                    <strong>NON_CONFORME</strong>&nbsp;: au moins un défaut atteint ou dépasse le
                    seuil de non-conformité.
                  </li>
                  <li>
                    <strong>A_VERIFIER</strong>&nbsp;: un défaut dépasse le seuil de vérification, la
                    netteté est jugée insuffisante, ou l’analyse Gemini n’a pas pu être exploitée
                    (repli sécurisé — jamais de verdict CONFORME par défaut).
                  </li>
                  <li>
                    <strong>CONFORME</strong>&nbsp;: aucun défaut ne dépasse les seuils et l’image
                    est jugée exploitable.
                  </li>
                </ul>
              </div>

              <div className="settings-form__actions">
                <button
                  type="submit"
                  className="btn btn--primary"
                  disabled={busy || !changed || !validation.values}
                >
                  {saving ? 'Enregistrement…' : 'Enregistrer les seuils'}
                </button>
                <button
                  type="button"
                  className="btn btn--ghost"
                  onClick={() => {
                    setDraft(toDraft(current));
                    setFeedback(null);
                    setServerError(null);
                  }}
                  disabled={busy || draft === null || !changed}
                >
                  Annuler les modifications
                </button>
                <button
                  type="button"
                  className="btn btn--ghost btn--danger-ghost"
                  onClick={() => void handleReset()}
                  disabled={busy || !settings.thresholds_overridden}
                  title={
                    settings.thresholds_overridden
                      ? 'Restaure les seuils par défaut du backend'
                      : 'Les seuils par défaut sont déjà appliqués'
                  }
                >
                  {resetting ? 'Réinitialisation…' : 'Réinitialiser aux valeurs par défaut'}
                </button>
              </div>
              {saving || resetting ? (
                <p className="muted small">
                  <Spinner label="Communication avec le backend…" />
                </p>
              ) : null}
              <p className="muted small">
                Les seuils personnalisés sont enregistrés côté backend et s’appliquent aux
                prochaines inspections. Ils ne modifient pas les résultats déjà enregistrés.
              </p>
            </form>
          ) : (
            <LoadingPanel label="Préparation du formulaire…" />
          )}
        </section>

        <aside className="settings-side">
          <section className="card">
            <div className="card__head">
              <h2>Décision IA (Gemini)</h2>
              <ModeBadge mode={settings.gemini.mode} />
            </div>
            <dl className="kv-list kv-list--tight">
              <div>
                <dt>Modèle</dt>
                <dd>{settings.gemini.model}</dd>
              </div>
              <div>
                <dt>Version d’API</dt>
                <dd>{settings.gemini.api_version}</dd>
              </div>
              <div>
                <dt>Mode simulation</dt>
                <dd>{settings.gemini.mock_mode ? 'Activé (résultats SIMULÉS)' : 'Désactivé'}</dd>
              </div>
              <div>
                <dt>Clé API</dt>
                <dd>
                  {settings.gemini.api_key_configured
                    ? 'Configurée côté backend (jamais affichée)'
                    : 'Non configurée'}
                </dd>
              </div>
            </dl>
            <Notice tone="info" className="settings-secret-note">
              La clé <code>GEMINI_API_KEY</code> se configure uniquement dans{' '}
              <code>backend/.env</code>. Elle n’est jamais lisible, modifiable ni affichée via
              l’API ou cette interface.
            </Notice>
          </section>

          <section className="card">
            <div className="card__head">
              <h2>Vision &amp; uploads</h2>
            </div>
            <dl className="kv-list kv-list--tight">
              <div>
                <dt>Modèle de détection</dt>
                <dd>{settings.yolo_model}</dd>
              </div>
              <div>
                <dt>Confiance YOLO minimale</dt>
                <dd>{formatPercent(settings.yolo_confidence * 100, 0)}</dd>
              </div>
              <div>
                <dt>Zone d’inspection (x)</dt>
                <dd>
                  {formatPercent(settings.inspection_zone_x_min * 100, 0)} →{' '}
                  {formatPercent(settings.inspection_zone_x_max * 100, 0)}
                </dd>
              </div>
              <div>
                <dt>Images manquantes tolérées</dt>
                <dd>{settings.max_missing_frames}</dd>
              </div>
              <div>
                <dt>Crop minimal</dt>
                <dd>
                  {settings.min_crop_width} × {settings.min_crop_height} px · netteté ≥{' '}
                  {settings.min_crop_sharpness}
                </dd>
              </div>
              <div>
                <dt>Taille maximale d’envoi</dt>
                <dd>{settings.max_upload_size_mb} Mo</dd>
              </div>
              <div>
                <dt>Extensions acceptées</dt>
                <dd>{settings.allowed_video_extensions.map((ext) => `.${ext}`).join(', ')}</dd>
              </div>
            </dl>
            <p className="muted small">
              Ces paramètres sont définis dans <code>backend/.env</code> et ne sont pas modifiables
              depuis l’interface.
            </p>
          </section>
        </aside>
      </div>
    </div>
  );
}
