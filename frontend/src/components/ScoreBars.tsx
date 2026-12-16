import { classNames, formatPercent } from '../lib/format';
import { CLARITY_KEY, DEFECT_KEYS, defectLabel } from '../lib/labels';
import type { ThresholdValues } from '../lib/thresholds';
import type { DefectScore } from '../api/types';

const ORDERED_KEYS: readonly string[] = [...DEFECT_KEYS, CLARITY_KEY];

export type ScoreTone = 'ok' | 'warning' | 'danger' | 'neutral';

/**
 * Compare a probability with the thresholds returned by GET /api/settings.
 * Without thresholds (settings not loaded) nothing is judged: the score stays
 * neutral instead of being compared with invented values.
 */
export function scoreTone(
  key: string,
  probability: number,
  thresholds: ThresholdValues | null,
): ScoreTone {
  if (!thresholds) return 'neutral';
  if (key === CLARITY_KEY) {
    return probability >= thresholds.clarity_insufficient_threshold ? 'warning' : 'ok';
  }
  if (probability >= thresholds.defect_non_conforme_threshold) return 'danger';
  if (probability >= thresholds.defect_verifier_threshold) return 'warning';
  return 'ok';
}

export function ScoreBars({
  scores,
  thresholds,
  keys = ORDERED_KEYS,
  showThresholds = false,
  showConfidence = false,
}: {
  scores: Record<string, DefectScore>;
  thresholds: ThresholdValues | null;
  keys?: readonly string[];
  showThresholds?: boolean;
  showConfidence?: boolean;
}) {
  if (keys.length === 0) {
    return <p className="muted">Aucun score disponible.</p>;
  }

  return (
    <ul className="score-bars">
      {keys.map((key) => {
        const score = scores[key];
        const probability = score && Number.isFinite(score.probability) ? score.probability : null;
        const tone: ScoreTone =
          probability === null ? 'neutral' : scoreTone(key, probability, thresholds);
        const width = probability === null ? 0 : Math.min(100, Math.max(0, probability * 100));
        const showMarkers = showThresholds && thresholds !== null;

        return (
          <li key={key} className={classNames('score-row', `score-row--${tone}`)}>
            <div className="score-row__head">
              <span className="score-row__label">
                {defectLabel(key)}
                {key === CLARITY_KEY ? <span className="score-row__hint"> (qualité image)</span> : null}
              </span>
              <span className="score-row__value">
                {probability === null ? '—' : formatPercent(probability * 100, 0)}
              </span>
            </div>
            <div className="score-row__track" aria-hidden="true">
              <div className="score-row__fill" style={{ width: `${width}%` }} />
              {showMarkers && thresholds && key !== CLARITY_KEY ? (
                <>
                  <span
                    className="score-row__marker score-row__marker--verify"
                    style={{ left: `${thresholds.defect_verifier_threshold * 100}%` }}
                  />
                  <span
                    className="score-row__marker score-row__marker--reject"
                    style={{ left: `${thresholds.defect_non_conforme_threshold * 100}%` }}
                  />
                </>
              ) : null}
              {showMarkers && thresholds && key === CLARITY_KEY ? (
                <span
                  className="score-row__marker score-row__marker--verify"
                  style={{ left: `${thresholds.clarity_insufficient_threshold * 100}%` }}
                />
              ) : null}
            </div>
            {showConfidence && score ? (
              <div className="score-row__meta">
                Probabilité {formatPercent(score.probability * 100, 1)} · Confiance{' '}
                {formatPercent(score.confidence * 100, 1)}
              </div>
            ) : null}
          </li>
        );
      })}
    </ul>
  );
}
