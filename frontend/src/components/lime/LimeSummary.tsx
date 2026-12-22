import { classNames } from '../../lib/format';
import {
  LIME_FIDELITY_LABELS,
  formatR2,
  formatScorePoints,
  limeFidelityLabel,
} from '../../lib/lime';
import type { LimeSummaryProps } from './lime.types';

export function LimeSummary({ explanation }: LimeSummaryProps) {
  const plain = explanation.plain_language;

  if (!plain) {
    return (
      <section className="lime-level lime-summary" aria-labelledby="lime-summary-title">
        <h4 id="lime-summary-title" className="xai-subtitle">
          Résumé en français
        </h4>
        <p className="muted">
          Le résumé simplifié n’est pas disponible pour cette explication. Les régions influentes,
          les visualisations et les détails techniques restent consultables ci-dessous.
        </p>
        <p className="xai-caveat">
          Les zones mises en évidence décrivent une sensibilité locale aux perturbations de
          superpixels, pas une localisation certaine d’un défaut.
        </p>
      </section>
    );
  }

  const fidelity = plain.fidelity;
  const fidelityLabel = fidelity.label || LIME_FIDELITY_LABELS[fidelity.level] || limeFidelityLabel(fidelity.level);
  const warnings = plain.warnings ?? [];
  const limitations = plain.limitations ?? [];

  return (
    <section className="lime-level lime-summary" aria-labelledby="lime-summary-title">
      <h4 id="lime-summary-title" className="xai-subtitle">
        Résumé en français
      </h4>
      <p className="lime-summary__lead">{plain.summary}</p>

      <div className="lime-summary__scores">
        <span className="chip">
          Score Gemini original&nbsp;: {formatScorePoints(explanation.stored_score_points)}
        </span>
        <span className="chip">
          Score recalculé&nbsp;: {formatScorePoints(explanation.reference_score_points)}
        </span>
        <span className="chip">R² local&nbsp;: {formatR2(explanation.local_model_r2)}</span>
      </div>

      <div
        className={classNames(
          'lime-fidelity',
          `lime-fidelity--${fidelity.level}`,
          fidelity.is_warning && 'lime-fidelity--warning',
        )}
      >
        <strong>{fidelityLabel}</strong>
        <span>{fidelity.description}</span>
      </div>

      <div className="lime-summary__block">
        <h5>Interprétation</h5>
        <p>{plain.interpretation}</p>
      </div>

      {warnings.length > 0 ? (
        <ul className="lime-warnings" aria-label="Points de vigilance sur la qualité de l’explication">
          {warnings.map((warning) => (
            <li
              key={`${warning.code}-${warning.message}`}
              className={classNames(
                'lime-warning',
                `lime-warning--${warning.severity}`,
              )}
            >
              <span className="lime-warning__tag">
                {warning.severity === 'warning' ? 'Vigilance' : 'Information'}
              </span>
              <span>{warning.message}</span>
            </li>
          ))}
        </ul>
      ) : null}

      {limitations.length > 0 ? (
        <div className="lime-limitations">
          <strong>Limites de l’explication</strong>
          <ul>
            {limitations.map((limitation) => (
              <li key={limitation}>{limitation}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </section>
  );
}
