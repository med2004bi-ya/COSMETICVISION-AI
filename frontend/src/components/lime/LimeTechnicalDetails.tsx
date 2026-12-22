import { classNames, formatInteger } from '../../lib/format';
import {
  LIME_CACHE_NOTE,
  LIME_METRIC_HELP,
  LIME_REAL_SCORE_NOTE,
  LIME_SCORE_NOTE,
  formatAreaPercent,
  formatBBox,
  formatCentroid,
  formatContributionPoints,
  formatLimeDuration,
  formatLimeWeight,
  formatMaskMode,
  formatR2,
  formatScoreDelta,
  formatScorePoints,
  formatTokenCount,
  limeFidelityLabel,
  limeScoreDisplayLabel,
  limeScoreTargetLabel,
  stabilityRows,
} from '../../lib/lime';
import type { LimeTechnicalDetailsProps } from './lime.types';

function formatThreshold(value: number, digits = 2): string {
  return value.toLocaleString('fr-FR', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function TechnicalMetric({
  label,
  value,
  help,
}: {
  label: string;
  value: string;
  help?: string;
}) {
  return (
    <div className="lime-technical-metric">
      <dt>{label}</dt>
      <dd>
        <strong>{value}</strong>
        {help ? <span className="lime-metric-help">{help}</span> : null}
      </dd>
    </div>
  );
}

export function LimeTechnicalDetails({ explanation }: LimeTechnicalDetailsProps) {
  const summary = explanation.perturbation_summary;
  const params = explanation.parameters;
  const info = explanation.model_information;
  const plain = explanation.plain_language;
  const stability = stabilityRows(explanation.stability);
  const scoreRange =
    summary.min_score_points !== null && summary.max_score_points !== null
      ? `${formatScorePoints(summary.min_score_points)} – ${formatScorePoints(summary.max_score_points)}`
      : '—';
  const totalTokens = summary.tokens?.total_tokens;
  const thresholds = plain?.thresholds ?? {
    r2_low: 0.5,
    r2_good: 0.75,
    min_perturbations: 20,
    recommended_perturbations: 40,
    min_superpixels: 4,
    recommended_superpixels_min: 8,
    recommended_superpixels_max: 12,
  };
  const fidelityLabel =
    plain?.fidelity.label ?? limeFidelityLabel('unavailable');

  return (
    <details className="lime-details lime-technical-details">
      <summary>Détails techniques de l’explication</summary>
      <div className="lime-technical-body">
        <p className="detail-section__hint">
          Valeurs exactes utilisées pour construire l’explication. Les repères de fidélité, de
          perturbations et de superpixels sont des paramètres indicatifs propres au projet, pas des
          standards scientifiques universels.
        </p>

        <h5 className="lime-technical-heading">Scores et fidélité</h5>
        <dl className="lime-technical-grid">
          <TechnicalMetric
            label="Score Gemini original (stocké)"
            value={formatScorePoints(explanation.stored_score_points)}
            help={LIME_METRIC_HELP.storedScore}
          />
          <TechnicalMetric
            label="Score recalculé sur le crop original"
            value={formatScorePoints(explanation.reference_score_points)}
            help={LIME_METRIC_HELP.referenceScore}
          />
          <TechnicalMetric
            label="Écart recalcul − stocké"
            value={formatScoreDelta(summary.score_delta_vs_stored_points)}
            help={LIME_METRIC_HELP.scoreDelta}
          />
          <TechnicalMetric
            label="Prédiction du modèle local LIME"
            value={formatScorePoints(explanation.local_pred_score_points)}
            help={LIME_METRIC_HELP.localPrediction}
          />
          <TechnicalMetric
            label="R² local"
            value={formatR2(explanation.local_model_r2)}
            help={LIME_METRIC_HELP.localR2}
          />
          <TechnicalMetric
            label="Fidélité locale"
            value={fidelityLabel}
            help={plain?.fidelity.description}
          />
          <TechnicalMetric
            label="Score image entièrement masquée"
            value={formatScorePoints(summary.all_masked_score_points)}
            help={LIME_METRIC_HELP.allMasked}
          />
          <TechnicalMetric
            label="Effet du masquage complet"
            value={formatScoreDelta(summary.all_masked_delta_points)}
            help={LIME_METRIC_HELP.allMasked}
          />
          <TechnicalMetric
            label="Plage des scores perturbés (min – max)"
            value={scoreRange}
            help={LIME_METRIC_HELP.scoreRange}
          />
          <TechnicalMetric
            label="Score moyen des perturbations"
            value={`${formatScorePoints(summary.mean_score_points)} ± ${formatScorePoints(summary.std_score_points)}`}
            help={LIME_METRIC_HELP.perturbationStats}
          />
          <TechnicalMetric
            label="Scores perturbés modifiés"
            value={`${formatInteger(summary.changed_count)} (seuil ${formatScorePoints(summary.changed_threshold_points)})`}
            help={LIME_METRIC_HELP.changedCount}
          />
        </dl>

        <h5 className="lime-technical-heading">Contributions exactes par région</h5>
        <p className="detail-section__hint">{LIME_METRIC_HELP.contribution}</p>
        {explanation.contributions.length > 0 ? (
          <div className="xai-table-wrap">
            <table className="data-table xai-table lime-regions-table">
              <thead>
                <tr>
                  <th scope="col" title={LIME_METRIC_HELP.position}>
                    Région
                  </th>
                  <th scope="col" title={LIME_METRIC_HELP.contribution}>
                    Poids brut (P(vrai))
                  </th>
                  <th scope="col" title={LIME_METRIC_HELP.contribution}>
                    Contribution (points)
                  </th>
                  <th scope="col" title={LIME_METRIC_HELP.centroid}>
                    Centroïde
                  </th>
                  <th scope="col" title={LIME_METRIC_HELP.bbox}>
                    Boîte englobante
                  </th>
                  <th scope="col" title={LIME_METRIC_HELP.area}>
                    Aire
                  </th>
                </tr>
              </thead>
              <tbody>
                {[...explanation.contributions]
                  .sort(
                    (a, b) =>
                      (a.rank ?? Number.MAX_SAFE_INTEGER) -
                      (b.rank ?? Number.MAX_SAFE_INTEGER),
                  )
                  .map((region) => (
                    <tr key={region.superpixel_id}>
                      <td>Région {region.superpixel_id}</td>
                      <td className="xai-num">{formatLimeWeight(region.contribution)}</td>
                      <td className="xai-num">
                        {formatContributionPoints(region.contribution_points)}
                      </td>
                      <td>{formatCentroid(region.centroid_x, region.centroid_y)}</td>
                      <td>{formatBBox(region.bbox)}</td>
                      <td className="xai-num">{formatAreaPercent(region.area_ratio)}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="muted small">Aucune contribution enregistrée pour ce critère.</p>
        )}

        <h5 className="lime-technical-heading">Perturbations et paramètres</h5>
        <dl className="lime-technical-grid">
          <TechnicalMetric
            label="Perturbations demandées"
            value={formatInteger(summary.requested_perturbations)}
            help={LIME_METRIC_HELP.perturbations}
          />
          <TechnicalMetric
            label="Masques uniques évalués"
            value={formatInteger(summary.unique_masks_evaluated)}
            help={LIME_METRIC_HELP.perturbations}
          />
          <TechnicalMetric
            label="Superpixels demandés / réels"
            value={`${formatInteger(summary.requested_superpixels)} / ${formatInteger(summary.actual_superpixels)}`}
            help={LIME_METRIC_HELP.superpixels}
          />
          <TechnicalMetric
            label="Graine aléatoire"
            value={formatInteger(params.seed)}
            help={LIME_METRIC_HELP.seed}
          />
          <TechnicalMetric
            label="Masquage des superpixels"
            value={formatMaskMode(params.mask_mode)}
            help={LIME_METRIC_HELP.maskMode}
          />
          <TechnicalMetric
            label="Qualité JPEG"
            value={formatInteger(params.jpeg_quality)}
            help={LIME_METRIC_HELP.jpegQuality}
          />
          <TechnicalMetric
            label="Seuil de contribution faible"
            value={formatScorePoints(params.weak_threshold * 100)}
            help={LIME_METRIC_HELP.weakThreshold}
          />
          <TechnicalMetric
            label="Compacité SLIC"
            value={params.compactness.toLocaleString('fr-FR', { maximumFractionDigits: 2 })}
            help={LIME_METRIC_HELP.compactness}
          />
          <TechnicalMetric
            label="Segmentation"
            value={info.segmentation}
            help={LIME_METRIC_HELP.segmentation}
          />
          <TechnicalMetric
            label="Encodage image"
            value={`${info.image_encoding} (qualité ${formatInteger(info.jpeg_quality)})`}
            help={LIME_METRIC_HELP.jpegQuality}
          />
        </dl>

        <h5 className="lime-technical-heading">Coût et appels Gemini</h5>
        <dl className="lime-technical-grid">
          <TechnicalMetric
            label="Appels Gemini réussis / tentés"
            value={`${formatInteger(summary.api_calls_successful)} / ${formatInteger(summary.api_calls_attempted)}`}
            help={LIME_METRIC_HELP.apiCalls}
          />
          <TechnicalMetric
            label="Réessais"
            value={formatInteger(summary.retries)}
            help={LIME_METRIC_HELP.apiCalls}
          />
          <TechnicalMetric
            label="Réponses servies par le cache"
            value={formatInteger(summary.cache_hits)}
            help={LIME_METRIC_HELP.apiCalls}
          />
          <TechnicalMetric
            label="Durée de génération"
            value={formatLimeDuration(summary.duration_ms)}
            help={LIME_METRIC_HELP.duration}
          />
          <TechnicalMetric
            label="Latence Gemini moyenne / max"
            value={`${
              summary.api_latency_ms_avg !== null
                ? formatLimeDuration(summary.api_latency_ms_avg)
                : '—'
            } / ${
              summary.api_latency_ms_max !== null
                ? formatLimeDuration(summary.api_latency_ms_max)
                : '—'
            }`}
            help={LIME_METRIC_HELP.apiCalls}
          />
          <TechnicalMetric
            label="Tokens (total)"
            value={totalTokens !== undefined ? formatTokenCount(totalTokens) : '—'}
            help={LIME_METRIC_HELP.tokens}
          />
        </dl>

        <h5 className="lime-technical-heading">Stabilité multi-exécutions</h5>
        <p className="detail-section__hint">{LIME_METRIC_HELP.stability}</p>
        {stability.length > 0 ? (
          <dl className="lime-technical-grid">
            {stability.map((row) => (
              <TechnicalMetric key={row.label} label={row.label} value={row.value} />
            ))}
          </dl>
        ) : (
          <p className="muted small">
            Aucune métrique de stabilité multi-exécutions n’est disponible pour cette explication.
            Aucune stabilité n’est estimée sans répétitions réelles.
          </p>
        )}

        <h5 className="lime-technical-heading">Méthode, modèle et garde-fous</h5>
        <dl className="lime-technical-grid">
          <TechnicalMetric label="Version API Gemini" value={info.gemini_api_version ?? '—'} />
          <TechnicalMetric
            label="Modèle Gemini"
            value={info.gemini_model}
            help={LIME_METRIC_HELP.model}
          />
          <TechnicalMetric label="Mode Gemini" value={info.gemini_mode} />
          <TechnicalMetric
            label="Formulation d’inspection réutilisée"
            value={info.prompt_reused ? 'Oui, à l’identique' : 'Non'}
          />
          <TechnicalMetric
            label="Contexte partagé réutilisé"
            value={info.shared_context_reused ? 'Oui' : 'Non'}
          />
          <TechnicalMetric
            label="Questions par appel"
            value={formatInteger(info.questions_count)}
          />
          <TechnicalMetric
            label="Cible du score"
            value={limeScoreTargetLabel(info.score_target)}
          />
          <TechnicalMetric
            label="Affichage du score"
            value={limeScoreDisplayLabel(info.score_display)}
          />
          <TechnicalMetric label="Résolution demandée" value={info.image_resolution} />
          <TechnicalMetric label="Version LIME" value={info.lime_version ?? '—'} />
          <TechnicalMetric
            label="Version scikit-image"
            value={info.skimage_version ?? '—'}
          />
        </dl>

        <div className={classNames('lime-thresholds-note')}>
          <strong>Repères indicatifs du projet</strong>
          <span>
            R² local&nbsp;: moins de {formatThreshold(thresholds.r2_low)} → fidélité faible&nbsp;;
            de {formatThreshold(thresholds.r2_low)} à moins de{' '}
            {formatThreshold(thresholds.r2_good)} → fidélité modérée&nbsp;;{' '}
            {formatThreshold(thresholds.r2_good)} ou plus → bonne fidélité. Perturbations&nbsp;:
            minimum technique {thresholds.min_perturbations}, valeur recommandée{' '}
            {thresholds.recommended_perturbations}. Superpixels&nbsp;: minimum technique{' '}
            {thresholds.min_superpixels}, plage recommandée{' '}
            {thresholds.recommended_superpixels_min} à{' '}
            {thresholds.recommended_superpixels_max}.
          </span>
        </div>

        <ul className="lime-caveat-list">
          {explanation.caveats.map((caveat) => (
            <li key={caveat}>{caveat}</li>
          ))}
          <li>{LIME_SCORE_NOTE}</li>
          <li>{LIME_REAL_SCORE_NOTE}</li>
          <li>{LIME_CACHE_NOTE}</li>
          <li>
            La boîte YOLO/ByteTrack localise le flacon uniquement. Grad-CAM sur la détection YOLO
            est étudié pour la phase 2 et n’explique pas les scores Gemini.
          </li>
        </ul>
      </div>
    </details>
  );
}
