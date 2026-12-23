import { SimpleXaiPanel } from './SimpleXaiPanel';
import { useEffect, useState, type ReactNode } from 'react';
import { assetUrl, isAbortError, toApiError, type ApiError } from '../api/client';
import { getProductXai } from '../api/endpoints';
import type {
  ProductInspection,
  ProductXaiResponse,
  Severity,
  Verdict,
  XaiCriterionResult,
  XaiDecisionReason,
  XaiDecisionThresholds,
  XaiEvidenceImage,
  XaiModelInformation,
  XaiQualityInformation,
  XaiTraceStep,
} from '../api/types';
import { classNames, formatDateTime, formatInteger, formatPercent } from '../lib/format';
import { SEVERITY_LABELS, VERDICT_LABELS, defectLabel } from '../lib/labels';
import {
  EVIDENCE_LABELS,
  SCORE_CAVEAT,
  buildCriterionThresholdSummary,
  criterionResultTone,
  cropQualityRows,
  decisionSourceLabel,
  evidenceReasonLabel,
  formatScoreValue,
  formatSeconds,
  formatThresholdValue,
  formatTraceValue,
  modelModeLabel,
  qualityReasonLabel,
  resultLabel,
  splitExplanation,
  thresholdSourceLabel,
} from '../lib/xai';
import { MockBadge, SeverityBadge, VerdictBadge } from './Badges';
import { LimePanel } from './lime/LimePanel';
import { ErrorPanel, LoadingPanel, Notice } from './States';

type XaiLoadState =
  | { status: 'loading' }
  | { status: 'ready'; data: ProductXaiResponse }
  | { status: 'error'; error: ApiError };

const ROLE_LABELS: Record<string, string> = {
  yolo: 'YOLO',
  decision_engine: 'Moteur de décision',
  gemini: 'Gemini',
};

function roleLabel(key: string): string {
  return ROLE_LABELS[key] ?? key;
}

function verdictText(value: string): string {
  return value in VERDICT_LABELS ? VERDICT_LABELS[value as Verdict] : value;
}

function severityText(value: string): string {
  return value in SEVERITY_LABELS ? SEVERITY_LABELS[value as Severity] : value;
}

function formatPlainNumber(value: number | null, digits = 2): string {
  if (value === null || !Number.isFinite(value)) return '—';
  return value.toLocaleString('fr-FR', { maximumFractionDigits: digits });
}

function asRecord(value: unknown): Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}

function asNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function yesNo(value: unknown): string {
  return typeof value === 'boolean' ? (value ? 'Oui' : 'Non') : formatTraceValue(value);
}

export function XaiPanel({ product }: { product: ProductInspection }) {
  const [state, setState] = useState<XaiLoadState>({ status: 'loading' });
  const [reloadKey, setReloadKey] = useState(0);
  const [view, setView] = useState<'simple' | 'details'>('simple');

  useEffect(() => {
    const controller = new AbortController();
    setState({ status: 'loading' });
    getProductXai(product.batch_id, product.track_id, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) {
          setState({ status: 'ready', data });
        }
      })
      .catch((error: unknown) => {
        if (isAbortError(error) || controller.signal.aborted) return;
        setState({ status: 'error', error: toApiError(error) });
      });
    return () => controller.abort();
  }, [product.batch_id, product.track_id, reloadKey]);

  if (state.status === 'loading') {
    return (
      <div className="xai-tab-panel">
        <LoadingPanel label="Chargement de l’explication XAI…" />
      </div>
    );
  }

  if (state.status === 'error') {
    return (
      <div className="xai-tab-panel">
        <ErrorPanel
          error={state.error}
          title="Impossible de charger l’explication XAI"
          onRetry={() => setReloadKey((key) => key + 1)}
        />
      </div>
    );
  }

  return (
  <div>
    <div className="simple-xai__switch">
      <button
        type="button"
        className={`btn ${view === 'simple' ? 'btn--primary' : 'btn--ghost'}`}
        onClick={() => setView('simple')}
      >
        Vue simple
      </button>

      <button
        type="button"
        className={`btn ${view === 'details' ? 'btn--primary' : 'btn--ghost'}`}
        onClick={() => setView('details')}
      >
        Détails techniques
      </button>
    </div>

    {view === 'simple' ? (
      <SimpleXaiPanel data={state.data} />
    ) : (
      <XaiContent data={state.data} trackId={product.track_id} />
    )}
  </div>
);
}

function XaiContent({ data, trackId }: { data: ProductXaiResponse; trackId: number }) {
  const source = data.model_information.decision_source;
  const isMock = data.model_information.is_mock || source === 'simulated';
  const paragraphs = splitExplanation(data.explanation);
  const criteria = data.criteria_results;
  const criterionInterpretation = criteria.find(
    (item) => typeof item.score_interpretation === 'string' && item.score_interpretation.trim(),
  )?.score_interpretation;
  const scoreCaveat = criterionInterpretation ?? SCORE_CAVEAT;
  const traceSteps = [...data.decision_trace.steps].sort((a, b) => a.order - b.order);
  const traceGeneratedFrom =
    data.decision_trace.generated_from === 'structured_inspection_results'
      ? 'résultats structurés'
      : data.decision_trace.generated_from;

  const guardrailNotes: string[] = [];
  if (!data.guardrails.scores_calibrated) {
    guardrailNotes.push(
      'Les scores P(vrai) et indices de confiance sont ceux déclarés par l’API : ce ne sont pas des probabilités calibrées et aucune intervalle de confiance statistique n’est fournie.',
    );
  }
  if (!data.guardrails.is_causal_proof) {
    guardrailNotes.push(
      'L’explication est une restitution déterministe des résultats structurés : elle ne constitue pas une preuve causale.',
    );
  }
  if (!data.guardrails.gemini_internal_reasoning_available) {
    guardrailNotes.push(
      'Le raisonnement interne de Gemini n’est pas disponible et n’est pas reconstitué.',
    );
  }
  if (
    !data.guardrails.defect_localization_available ||
    data.guardrails.yolo_bbox_localizes === 'bottle_only'
  ) {
    guardrailNotes.push(
      'Aucune localisation certaine du défaut n’est disponible : la boîte YOLO localise le flacon uniquement. L’explication LIME à la demande mesure la sensibilité locale du score Gemini aux perturbations de zones, sans localiser avec certitude un défaut.',
    );
  }
  if (data.guardrails.text_generated_from === 'structured_results') {
    guardrailNotes.push(
      'Le texte de justification est généré depuis les résultats structurés, sans appel LLM.',
    );
  }
  if (guardrailNotes.length === 0) {
    guardrailNotes.push('Aucun garde-fou supplémentaire n’est signalé pour ce produit.');
  }

  return (
    <div className="xai-tab-panel">
      <header className="xai-head">
        <div>
          <p className="eyebrow">IA explicable (XAI)</p>
          <h3 className="xai-head__title">Explication de la décision — flacon #{trackId}</h3>
          <p className="muted small">
            Trace déterministe : image → critères → scores → règles → verdict → justification.
            {data.xai_created_at
              ? ` Enregistrée le ${formatDateTime(data.xai_created_at)}.`
              : ' Reconstruction en lecture seule.'}
          </p>
        </div>
        <div className="xai-badges">
          <VerdictBadge verdict={data.verdict} />
          <SeverityBadge severity={data.severity} />
          <span
            className={classNames(
              'chip',
              source === 'gemini'
                ? 'chip--source-gemini'
                : source === 'fallback'
                  ? 'chip--source-fallback'
                  : source === 'simulated'
                    ? 'chip--mock'
                    : null,
            )}
          >
            Source&nbsp;: {decisionSourceLabel(source)}
          </span>
          <span className="chip">{data.persisted ? 'Trace persistée' : 'Lecture seule'}</span>
          {isMock ? <MockBadge compact /> : null}
        </div>
      </header>

      {data.legacy ? (
        <Notice tone="warning" title="Trace XAI reconstruite en lecture seule">
          <p>
            Ce produit est antérieur à l’enregistrement des preuves XAI&nbsp;: les scores, le verdict
            et les motifs sont restitués depuis les résultats stockés, sans preuve originale/annotée
            ni instantané d’origine des seuils. Aucune donnée n’a été inventée.
          </p>
          {data.warnings.length > 0 ? (
            <ul className="xai-warning-list">
              {data.warnings.map((warning, index) => (
                <li key={index}>{warning}</li>
              ))}
            </ul>
          ) : null}
        </Notice>
      ) : data.warnings.length > 0 ? (
        <Notice tone="warning" title="Avertissements XAI">
          <ul className="xai-warning-list">
            {data.warnings.map((warning, index) => (
              <li key={index}>{warning}</li>
            ))}
          </ul>
        </Notice>
      ) : null}

      {isMock ? (
        <Notice tone="mock" title="Résultats simulés (SIMULÉ)">
          Les scores et le verdict de ce flacon proviennent d’une simulation&nbsp;: aucune prédiction
          réelle de l’API Gemini n’a été utilisée.
          {data.model_information.simulation_note ? (
            <p className="notice__meta">{data.model_information.simulation_note}</p>
          ) : null}
        </Notice>
      ) : null}

      {source === 'fallback' ? (
        <Notice tone="warning" title="Repli sécurisé — contrôle humain requis">
          Aucune décision automatisée fiable n’a pu être produite pour ce flacon&nbsp;; il est classé{' '}
          <strong>A_VERIFIER</strong>. Aucun défaut n’est déduit en l’absence de résultat exploitable.
        </Notice>
      ) : null}

      {data.detected_defects.length > 0 ? (
        <div className="detail-defects xai-defects">
          <span className="muted small">Défauts retenus&nbsp;:</span>
          {data.detected_defects.map((key) => (
            <span key={key} className="chip chip--defect chip--md">
              {defectLabel(key)}
            </span>
          ))}
        </div>
      ) : null}

      <section className="xai-section" aria-labelledby="xai-evidence-title">
        <h3 id="xai-evidence-title">Preuves visuelles</h3>
        <p className="detail-section__hint">
          Comparaison de l’image source, de la frame annotée et du crop analysé. La boîte YOLO
          localise le flacon, jamais un défaut.
        </p>
        <div className="xai-evidence-grid">
          <EvidenceCard
            image={data.evidence_images.original}
            title={EVIDENCE_LABELS.original}
            description="Frame extraite de la vidéo à l’image analysée."
            trackId={trackId}
          />
          <EvidenceCard
            image={data.evidence_images.annotated}
            title={EVIDENCE_LABELS.annotated}
            description="Même frame avec la boîte de détection du flacon (YOLO/ByteTrack). Elle ne localise pas le défaut."
            trackId={trackId}
          />
          <EvidenceCard
            image={data.evidence_images.crop}
            title={EVIDENCE_LABELS.crop}
            description="Meilleur crop retenu pour l’analyse du flacon."
            trackId={trackId}
          />
        </div>
        <p className="xai-caveat">
          La boîte YOLO localise le flacon, jamais un défaut. Aucune localisation certaine de défaut
          (Grad-CAM, coordonnées Gemini) n’est fournie&nbsp;: Gemini ne retourne que des scores par
          question. L’explication LIME à la demande ci-dessous décrit la contribution locale de
          zones au score Gemini de chacun des 7 critères, sans constituer une localisation certaine.
        </p>
      </section>

      <section className="xai-section" aria-labelledby="xai-criteria-title">
        <h3 id="xai-criteria-title">Résultats par critère</h3>
        <p className="detail-section__hint">
          Les 7 critères sont affichés séparément avec leur résultat, les scores disponibles et leur
          incertitude. Un score absent est affiché «&nbsp;—&nbsp;» et le critère est marqué non
          évalué.
        </p>
        {criteria.length === 0 ? (
          <p className="muted">Aucun résultat de critère disponible pour ce produit.</p>
        ) : (
          <div className="xai-table-wrap">
            <table className="data-table xai-table">
              <thead>
                <tr>
                  <th scope="col">Critère</th>
                  <th scope="col">Résultat</th>
                  <th scope="col">P(vrai)</th>
                  <th scope="col">Confiance API</th>
                  <th scope="col">Seuils &amp; comparaison</th>
                  <th scope="col">Incertitude</th>
                </tr>
              </thead>
              <tbody>
                {criteria.map((criterion) => (
                  <CriterionRow key={criterion.key} criterion={criterion} />
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="xai-caveat">{scoreCaveat}</p>
      </section>

      <LimePanel batchId={data.batch_id} trackId={trackId} />

      <section className="xai-section" aria-labelledby="xai-justification-title">
        <h3 id="xai-justification-title">Justification</h3>
        <p className="detail-section__hint">
          Texte généré de façon déterministe à partir du verdict, des critères, des seuils et des
          motifs de décision. Ce n’est ni une preuve causale ni le raisonnement interne de Gemini.
        </p>
        {paragraphs.length > 0 ? (
          <div className="xai-prose">
            {paragraphs.map((paragraph, index) => (
              <p key={index}>{paragraph}</p>
            ))}
          </div>
        ) : (
          <p className="muted">Aucune justification textuelle disponible.</p>
        )}
      </section>

      <section className="xai-section" aria-labelledby="xai-trace-title">
        <h3 id="xai-trace-title">Règles et trace de décision</h3>
        <p className="detail-section__hint">
          Enchaînement déterministe&nbsp;: image → critères → scores → règles → verdict final →
          justification. Schéma {data.schema_version}.
        </p>
        <div className="xai-badges xai-trace-meta">
          <span className="chip">Source&nbsp;: {traceGeneratedFrom}</span>
          <span className="chip">
            {data.decision_trace.no_llm_generation ? 'Sans génération LLM' : 'Génération non précisée'}
          </span>
          {data.xai_created_at ? (
            <span className="chip">Créée le {formatDateTime(data.xai_created_at)}</span>
          ) : null}
        </div>

        <h4 className="xai-subtitle">Seuils appliqués</h4>
        <ThresholdsBlock thresholds={data.decision_thresholds} />

        <h4 className="xai-subtitle">Motifs de décision</h4>
        <ReasonsList reasons={data.decision_reasons} />

        <h4 className="xai-subtitle">Trace ordonnée</h4>
        {traceSteps.length === 0 ? (
          <p className="muted">Aucune étape de trace disponible.</p>
        ) : (
          <ol className="xai-trace">
            {traceSteps.map((step, index) => (
              <TraceStep key={`${step.order}-${step.key}-${index}`} step={step} />
            ))}
          </ol>
        )}
      </section>

      <section className="xai-section" aria-labelledby="xai-guardrails-title">
        <h3 id="xai-guardrails-title">Garde-fous et incertitude</h3>
        <ul className="xai-guardrail-list">
          {guardrailNotes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      </section>

      <div className="xai-duo">
        <ModelsSection model={data.model_information} />
        <QualitySection quality={data.quality_information} />
      </div>
    </div>
  );
}

function EvidenceCard({
  image,
  title,
  description,
  trackId,
}: {
  image: XaiEvidenceImage;
  title: string;
  description: string;
  trackId: number;
}) {
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    setFailed(false);
  }, [image.image_url]);

  const url = image.available ? assetUrl(image.image_url) : null;
  const showImage = Boolean(url) && !failed;
  const alt =
    image.kind === 'annotated'
      ? `Frame du flacon n°${trackId} avec boîte YOLO localisant le flacon, pas le défaut`
      : image.kind === 'crop'
        ? `Crop analysé du flacon n°${trackId}`
        : `Image originale du flacon n°${trackId}`;

  return (
    <article className="xai-evidence-card">
      <h4>{title}</h4>
      <div className="xai-evidence-card__frame">
        {showImage && url ? (
          <img src={url} alt={alt} onError={() => setFailed(true)} />
        ) : (
          <div className="xai-evidence-unavailable">
            <span className="xai-evidence-unavailable__icon" aria-hidden="true">
              ⊘
            </span>
            <span>
              {image.available && failed
                ? 'Image indisponible (échec du chargement).'
                : evidenceReasonLabel(image.reason)}
            </span>
            {image.available && failed ? (
              <code className="xai-evidence-code">image_load_failed</code>
            ) : image.reason ? (
              <code className="xai-evidence-code">{image.reason}</code>
            ) : null}
          </div>
        )}
      </div>
      {showImage && url ? (
        <div className="xai-evidence-card__actions">
          <a className="btn btn--small btn--ghost" href={url} target="_blank" rel="noreferrer">
            Ouvrir en plein format
          </a>
        </div>
      ) : null}
      <p className="muted small">{description}</p>
      <div className="xai-evidence-card__flags">
        {image.width !== null && image.height !== null ? (
          <span className="chip">
            {formatInteger(image.width)} × {formatInteger(image.height)} px
          </span>
        ) : null}
        {image.kind === 'annotated' && image.bbox ? (
          <span className="chip">
            Boîte flacon (YOLO)&nbsp;: x {image.bbox.x1}–{image.bbox.x2}, y {image.bbox.y1}–
            {image.bbox.y2}
          </span>
        ) : null}
        {image.kind === 'crop' && image.used_as_decision_input !== null ? (
          <span
            className={classNames(
              'chip',
              image.used_as_decision_input ? 'xai-flag--on' : 'xai-flag--off',
            )}
          >
            Entrée de décision&nbsp;: {image.used_as_decision_input ? 'oui' : 'non'}
          </span>
        ) : null}
        {image.kind === 'crop' && image.sent_to_gemini_api !== null ? (
          <span
            className={classNames('chip', image.sent_to_gemini_api ? 'xai-flag--on' : 'xai-flag--off')}
          >
            Envoyé à Gemini&nbsp;: {image.sent_to_gemini_api ? 'oui' : 'non'}
          </span>
        ) : null}
      </div>
      {image.note ? <p className="xai-evidence-card__note muted small">{image.note}</p> : null}
    </article>
  );
}

function CriterionRow({ criterion }: { criterion: XaiCriterionResult }) {
  const thresholdsSummary = buildCriterionThresholdSummary(criterion).join(' · ');
  return (
    <tr>
      <td>
        <strong>{criterion.label}</strong>
        <code className="xai-criterion-key">{criterion.key}</code>
        {criterion.note ? <span className="xai-cell-note">{criterion.note}</span> : null}
      </td>
      <td>
        <span
          className={classNames(
            'chip',
            'xai-result',
            `xai-result--${criterionResultTone(criterion.result)}`,
          )}
        >
          {criterion.result_label || resultLabel(criterion.result)}
        </span>
      </td>
      <td className="xai-num">
        {criterion.available && criterion.probability !== null
          ? formatScoreValue(criterion.probability)
          : '—'}
      </td>
      <td className="xai-num">
        {criterion.available && criterion.confidence !== null
          ? formatScoreValue(criterion.confidence)
          : '—'}
      </td>
      <td>
        {criterion.threshold_comparison ? (
          <span className="xai-comparison">{criterion.threshold_comparison}</span>
        ) : null}
        <span className="xai-threshold-inline">{thresholdsSummary || '—'}</span>
      </td>
      <td>
        <span className="xai-cell-note">{criterion.uncertainty_note || '—'}</span>
      </td>
    </tr>
  );
}

function ThresholdsBlock({ thresholds }: { thresholds: XaiDecisionThresholds }) {
  return (
    <div className="xai-thresholds">
      <dl className="meta-grid">
        <div>
          <dt>Non-conformité</dt>
          <dd>{formatThresholdValue(thresholds.defect_non_conforme)}</dd>
        </div>
        <div>
          <dt>Vérification</dt>
          <dd>{formatThresholdValue(thresholds.defect_verifier)}</dd>
        </div>
        <div>
          <dt>Qualité insuffisante</dt>
          <dd>{formatThresholdValue(thresholds.clarity_insufficient)}</dd>
        </div>
      </dl>
      <div className="xai-thresholds__meta">
        <span
          className={classNames('chip', thresholds.calibrated ? 'chip--tag-info' : 'xai-flag--off')}
        >
          {thresholds.calibrated ? 'Scores calibrés' : 'Scores non calibrés'}
        </span>
        <span className="muted small">{thresholdSourceLabel(thresholds.source)}</span>
      </div>
      {thresholds.legacy_reconstruction ? (
        <p className="xai-caveat xai-caveat--warning">
          Produit antérieur à l’enregistrement XAI&nbsp;: seuils reconstruits en lecture seule, sans
          instantané d’origine garanti.
        </p>
      ) : null}
    </div>
  );
}

function ReasonsList({ reasons }: { reasons: XaiDecisionReason[] }) {
  if (reasons.length === 0) {
    return <p className="muted">Aucun motif de décision structuré disponible.</p>;
  }
  return (
    <ol className="reason-list xai-reasons">
      {reasons.map((reason, index) => (
        <li key={`${index}-${reason.code}-${reason.raw}`}>
          <span>{reason.text_fr || reason.raw}</span>
          <code className="xai-reason-code">{reason.code}</code>
        </li>
      ))}
    </ol>
  );
}

function DetailItem({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div>
      <span className="xai-detail-label">{label}</span>
      <span className="xai-detail-value">{children}</span>
    </div>
  );
}

function TraceStep({ step }: { step: XaiTraceStep }) {
  return (
    <li className="xai-trace__step">
      <div className="xai-trace__head">
        <span className="xai-trace__num" aria-hidden="true">
          {step.order}
        </span>
        <span className="xai-trace__title">{step.title}</span>
        <code className="xai-trace__key">{step.key}</code>
      </div>
      <div className="xai-trace__body">
        <TraceDetails stepKey={step.key} details={step.details} />
      </div>
    </li>
  );
}

function TraceDetails({ stepKey, details }: { stepKey: string; details: Record<string, unknown> }) {
  if (stepKey === 'image') {
    const frameNumber = asNumber(details.frame_number);
    return (
      <>
        <div className="xai-detail-grid">
          <DetailItem label="Image (frame)">
            {frameNumber !== null ? `#${formatInteger(frameNumber)}` : '—'}
          </DetailItem>
          <DetailItem label="Horodatage">{formatSeconds(asNumber(details.timestamp_seconds))}</DetailItem>
          <DetailItem label="Image originale">{yesNo(details.original_available)}</DetailItem>
          <DetailItem label="Frame annotée">{yesNo(details.annotated_available)}</DetailItem>
          <DetailItem label="Crop">{yesNo(details.crop_available)}</DetailItem>
        </div>
        {typeof details.bbox_note === 'string' && details.bbox_note ? (
          <p className="xai-trace__note">{details.bbox_note}</p>
        ) : null}
      </>
    );
  }

  if (stepKey === 'criteria') {
    const items = Array.isArray(details.criteria)
      ? details.criteria.map((entry) => asRecord(entry))
      : [];
    if (items.length === 0) {
      return <p className="muted small">Aucun critère dans la trace.</p>;
    }
    return (
      <ul className="xai-trace__criteria">
        {items.map((item, index) => {
          const key = typeof item.key === 'string' ? item.key : `critere_${index + 1}`;
          const label = typeof item.label === 'string' ? item.label : key;
          const result = typeof item.result === 'string' ? resultLabel(item.result) : '—';
          const probability = asNumber(item.probability);
          const confidence = asNumber(item.confidence);
          return (
            <li key={`${key}-${index}`}>
              <strong>{label}</strong>&nbsp;: {result}
              {probability !== null ? ` · P(vrai) ${formatScoreValue(probability)}` : ''}
              {confidence !== null ? ` · confiance API ${formatScoreValue(confidence)}` : ''}
            </li>
          );
        })}
      </ul>
    );
  }

  if (stepKey === 'scores') {
    const available = asNumber(details.available_count);
    const total = asNumber(details.total_count);
    const calibrated = details.calibrated === true;
    return (
      <>
        <div className="xai-detail-grid">
          <DetailItem label="Scores disponibles">
            {available !== null && total !== null
              ? `${formatInteger(available)} / ${formatInteger(total)}`
              : '—'}
          </DetailItem>
          <DetailItem label="Probabilités calibrées">{calibrated ? 'Oui' : 'Non'}</DetailItem>
        </div>
        {typeof details.interpretation === 'string' && details.interpretation ? (
          <p className="xai-trace__note">{details.interpretation}</p>
        ) : null}
      </>
    );
  }

  if (stepKey === 'decision_rules') {
    const thresholds = asRecord(details.thresholds);
    const rawReasons: unknown[] = Array.isArray(details.reasons) ? details.reasons : [];
    return (
      <>
        <div className="xai-detail-grid">
          <DetailItem label="Seuil de non-conformité">
            {formatThresholdValue(asNumber(thresholds.defect_non_conforme))}
          </DetailItem>
          <DetailItem label="Seuil de vérification">
            {formatThresholdValue(asNumber(thresholds.defect_verifier))}
          </DetailItem>
          <DetailItem label="Seuil de qualité insuffisante">
            {formatThresholdValue(asNumber(thresholds.clarity_insufficient))}
          </DetailItem>
        </div>
        {rawReasons.length > 0 ? (
          <ul className="xai-trace__criteria">
            {rawReasons.map((entry, index) => {
              const record = asRecord(entry);
              const code = typeof record.code === 'string' ? record.code : '';
              const text =
                typeof record.text_fr === 'string' && record.text_fr
                  ? record.text_fr
                  : typeof entry === 'string'
                    ? entry
                    : typeof record.raw === 'string'
                      ? record.raw
                      : formatTraceValue(entry);
              return (
                <li key={`${code}-${index}`}>
                  {text}
                  {code ? <code className="xai-reason-code">{code}</code> : null}
                </li>
              );
            })}
          </ul>
        ) : (
          <p className="xai-trace__note">Aucun motif enregistré dans cette étape.</p>
        )}
      </>
    );
  }

  if (stepKey === 'final_verdict') {
    const verdictValue = typeof details.verdict === 'string' ? details.verdict : '';
    const severityValue = typeof details.severity === 'string' ? details.severity : '';
    const defects = Array.isArray(details.detected_defects)
      ? details.detected_defects.map((item) =>
          typeof item === 'string' ? defectLabel(item) : formatTraceValue(item),
        )
      : [];
    const decisionSource = typeof details.decision_source === 'string' ? details.decision_source : '';
    return (
      <div className="xai-detail-grid">
        <DetailItem label="Verdict">
          {verdictValue ? `${verdictText(verdictValue)} (${verdictValue})` : '—'}
        </DetailItem>
        <DetailItem label="Gravité">
          {severityValue ? severityText(severityValue) : '—'}
        </DetailItem>
        <DetailItem label="Défauts retenus">
          {defects.length > 0 ? defects.join(', ') : 'Aucun'}
        </DetailItem>
        <DetailItem label="Source de décision">
          {decisionSource ? decisionSourceLabel(decisionSource) : '—'}
        </DetailItem>
        <DetailItem label="Mode simulé">{yesNo(details.is_mock)}</DetailItem>
      </div>
    );
  }

  if (stepKey === 'justification') {
    return (
      <div className="xai-detail-grid">
        <DetailItem label="Généré depuis">
          {details.generated_from === 'structured_results'
            ? 'Résultats structurés'
            : formatTraceValue(details.generated_from)}
        </DetailItem>
        <DetailItem label="Preuve causale">{yesNo(details.is_causal_proof)}</DetailItem>
        <DetailItem label="Raisonnement interne LLM/Gemini">
          {yesNo(details.llm_internal_reasoning_available)}
        </DetailItem>
        <DetailItem label="Localisation du défaut">
          {yesNo(details.defect_localization_available)}
        </DetailItem>
      </div>
    );
  }

  const entries = Object.entries(details);
  if (entries.length === 0) {
    return <p className="muted small">Aucun détail pour cette étape.</p>;
  }
  return (
    <div className="xai-detail-grid">
      {entries.map(([key, value]) => (
        <DetailItem key={key} label={key}>
          {formatTraceValue(value)}
        </DetailItem>
      ))}
    </div>
  );
}

function ModelsSection({ model }: { model: XaiModelInformation }) {
  const roles = Object.entries(model.roles);
  return (
    <section className="xai-section" aria-labelledby="xai-models-title">
      <h3 id="xai-models-title">Modèles et rôles</h3>
      <dl className="meta-grid">
        <div>
          <dt>Source de décision</dt>
          <dd>{decisionSourceLabel(model.decision_source)}</dd>
        </div>
        <div>
          <dt>Mode</dt>
          <dd>{modelModeLabel(model.mode)}</dd>
        </div>
        <div>
          <dt>Modèle YOLO</dt>
          <dd>{model.yolo_model}</dd>
        </div>
        <div>
          <dt>Suivi (tracker)</dt>
          <dd>{model.yolo_tracker}</dd>
        </div>
        <div>
          <dt>Modèle Gemini</dt>
          <dd>{model.gemini_model}</dd>
        </div>
        <div>
          <dt>Version API Gemini</dt>
          <dd>{model.gemini_api_version ?? '—'}</dd>
        </div>
        <div>
          <dt>Scores calibrés</dt>
          <dd>{model.scores_calibrated ? 'Oui' : 'Non'}</dd>
        </div>
        <div>
          <dt>Raisonnement interne Gemini</dt>
          <dd>{model.gemini_internal_reasoning_available ? 'Disponible' : 'Non disponible'}</dd>
        </div>
        <div>
          <dt>Localisation du défaut</dt>
          <dd>{model.defect_localization_available ? 'Disponible' : 'Non disponible'}</dd>
        </div>
      </dl>
      {model.simulation_note ? <p className="xai-note">{model.simulation_note}</p> : null}
      {model.mock_archetype ? (
        <p className="xai-note">
          Profil simulé&nbsp;: <code>{model.mock_archetype}</code>
        </p>
      ) : null}
      {roles.length > 0 ? (
        <>
          <h4 className="xai-subtitle">Rôles dans la chaîne</h4>
          <ul className="xai-role-list">
            {roles.map(([key, role]) => (
              <li key={key}>
                <strong>{roleLabel(key)}&nbsp;:</strong> {role}
              </li>
            ))}
          </ul>
        </>
      ) : null}
    </section>
  );
}

function QualitySection({ quality }: { quality: XaiQualityInformation }) {
  const qualityRows = cropQualityRows(quality.crop_quality);
  const dimensions =
    quality.frame_size.width !== null && quality.frame_size.height !== null
      ? `${formatInteger(quality.frame_size.width)} × ${formatInteger(quality.frame_size.height)} px`
      : '—';
  return (
    <section className="xai-section" aria-labelledby="xai-quality-title">
      <h3 id="xai-quality-title">Qualité d’image et crop</h3>
      {!quality.available ? (
        <p className="xai-caveat xai-caveat--warning">
          Évaluation complète du crop indisponible&nbsp;: {qualityReasonLabel(quality.reason)}
        </p>
      ) : null}
      <dl className="meta-grid">
        <div>
          <dt>Image (frame)</dt>
          <dd>#{formatInteger(quality.frame.frame_number)}</dd>
        </div>
        <div>
          <dt>Horodatage</dt>
          <dd>{formatSeconds(quality.frame.timestamp_seconds)}</dd>
        </div>
        <div>
          <dt>Cadence vidéo</dt>
          <dd>
            {quality.frame.fps !== null
              ? `${quality.frame.fps.toLocaleString('fr-FR', { maximumFractionDigits: 2 })} i/s`
              : '—'}
          </dd>
        </div>
        <div>
          <dt>Résolution de la frame</dt>
          <dd>{dimensions}</dd>
        </div>
        <div>
          <dt>Confiance YOLO</dt>
          <dd>{formatPercent(quality.yolo_confidence * 100, 0)}</dd>
        </div>
        <div>
          <dt>Netteté (var. Laplacien)</dt>
          <dd>{formatPlainNumber(quality.sharpness_score)}</dd>
        </div>
        <div>
          <dt>Visibilité du crop</dt>
          <dd>
            {quality.visibility_score !== null
              ? formatPercent(quality.visibility_score * 100, 0)
              : '—'}
          </dd>
        </div>
        <div>
          <dt>Localisation du défaut</dt>
          <dd>{quality.defect_localization_available ? 'Disponible' : 'Non disponible'}</dd>
        </div>
      </dl>
      {qualityRows.length > 0 ? (
        <>
          <h4 className="xai-subtitle">Métriques du crop</h4>
          <dl className="meta-grid">
            {qualityRows.map((row) => (
              <div key={row.label}>
                <dt>{row.label}</dt>
                <dd>{row.value}</dd>
              </div>
            ))}
          </dl>
        </>
      ) : null}
      {quality.bbox_note ? <p className="xai-note">{quality.bbox_note}</p> : null}
    </section>
  );
}
