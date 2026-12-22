import { classNames } from '../../lib/format';
import {
  LIME_METRIC_HELP,
  formatAreaPercent,
  formatBBox,
  formatCentroid,
  formatContributionPoints,
  limeDirectionDescription,
  limePlainDirectionLabel,
  limeSimpleEffectLabel,
  rankedRegions,
} from '../../lib/lime';
import type {
  LimeContributionsTableProps,
  LimeInfluentialRegionsProps,
  LimePlainRegion,
} from './lime.types';

function regionsForDisplay(explanation: LimeInfluentialRegionsProps['explanation']): LimePlainRegion[] {
  const plainRegions = explanation.plain_language?.top_regions;
  if (plainRegions && plainRegions.length > 0) return plainRegions;
  return rankedRegions(explanation).map((region, index) => ({
    superpixel_id: region.superpixel_id,
    rank: region.rank ?? index + 1,
    contribution_points: region.contribution_points,
    direction: region.direction,
    simple_effect: limeSimpleEffectLabel(region.direction),
    position_label: 'position non disponible',
    position_available: false,
  }));
}

export function LimeInfluentialRegions({ explanation }: LimeInfluentialRegionsProps) {
  const regions = regionsForDisplay(explanation);

  return (
    <section className="lime-level lime-influential" aria-labelledby="lime-influential-title">
      <h4 id="lime-influential-title" className="xai-subtitle">
        Régions les plus influentes
      </h4>
      <p className="detail-section__hint">
        Les trois régions dont la contribution locale au score est la plus forte en valeur absolue.
        Une contribution positive soutient le score (son masquage le fait baisser)&nbsp;; une
        contribution négative le réduit localement (son masquage le fait monter).
      </p>
      {regions.length === 0 ? (
        <p className="muted">Aucune contribution exploitable n’est disponible pour ce critère.</p>
      ) : (
        <ol className="lime-regions">
          {regions.map((region) => (
            <li
              key={region.superpixel_id}
              className={classNames(
                'lime-region-card',
                `lime-region-card--${region.direction}`,
              )}
            >
              <div className="lime-region-card__head">
                <span
                  className={classNames(
                    'lime-region-number',
                    `lime-direction--${region.direction}`,
                  )}
                  aria-hidden="true"
                >
                  {region.superpixel_id}
                </span>
                <div>
                  <strong>Région {region.superpixel_id}</strong>
                  <span className="lime-region-card__rank">Rang #{region.rank}</span>
                </div>
              </div>
              <strong className="lime-region-card__value">
                {formatContributionPoints(region.contribution_points)}
              </strong>
              <span
                className={classNames(
                  'chip',
                  'lime-direction',
                  `lime-direction--${region.direction}`,
                )}
              >
                {region.simple_effect || limePlainDirectionLabel(region.direction)}
              </span>
              <span className="lime-region-card__position">{region.position_label}</span>
              <p className="muted small">{limeDirectionDescription(region.direction)}</p>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}

export function LimeContributionsTable({ explanation }: LimeContributionsTableProps) {
  const contributions = [...explanation.contributions].sort(
    (a, b) => (a.rank ?? Number.MAX_SAFE_INTEGER) - (b.rank ?? Number.MAX_SAFE_INTEGER),
  );
  const topIds = new Set(
    (explanation.plain_language?.top_regions ?? rankedRegions(explanation)).map(
      (region) => region.superpixel_id,
    ),
  );

  return (
    <section className="lime-level lime-contributions" aria-labelledby="lime-contributions-title">
      <h4 id="lime-contributions-title" className="xai-subtitle">
        Tableau des contributions détaillées
      </h4>
      <p className="detail-section__hint">
        Chaque ligne correspond à une région numérotée. La contribution est exprimée en points
        (P(vrai) × 100)&nbsp;: positive, elle soutient le score&nbsp;; négative, elle le réduit
        localement. Les numéros correspondent aux pastilles affichées sur les visualisations.
      </p>
      {contributions.length === 0 ? (
        <p className="muted">Aucune contribution exploitable n’est disponible pour ce critère.</p>
      ) : (
        <div className="xai-table-wrap">
          <table className="data-table xai-table lime-regions-table">
            <thead>
              <tr>
                <th scope="col" title={LIME_METRIC_HELP.regionRank}>
                  Rang
                </th>
                <th scope="col" title={LIME_METRIC_HELP.position}>
                  Région
                </th>
                <th scope="col" title={LIME_METRIC_HELP.contribution}>
                  Effet local
                </th>
                <th scope="col" title={LIME_METRIC_HELP.contribution}>
                  Contribution
                </th>
                <th scope="col" title={LIME_METRIC_HELP.area}>
                  Aire
                </th>
                <th scope="col" title={LIME_METRIC_HELP.centroid}>
                  Centroïde
                </th>
                <th scope="col" title={LIME_METRIC_HELP.bbox}>
                  Boîte englobante
                </th>
              </tr>
            </thead>
            <tbody>
              {contributions.map((region) => (
                <tr
                  key={region.superpixel_id}
                  className={classNames(topIds.has(region.superpixel_id) && 'lime-contrib-row--top')}
                >
                  <td className="xai-num">#{region.rank}</td>
                  <td>
                    <span className="lime-region-cell">
                      <span
                        className={classNames(
                          'lime-region-number',
                          `lime-direction--${region.direction}`,
                        )}
                        aria-hidden="true"
                      >
                        {region.superpixel_id}
                      </span>
                      <span>Région {region.superpixel_id}</span>
                    </span>
                  </td>
                  <td>
                    <span
                      className={classNames(
                        'chip',
                        'lime-direction',
                        `lime-direction--${region.direction}`,
                      )}
                    >
                      {limePlainDirectionLabel(region.direction)}
                    </span>
                  </td>
                  <td className="xai-num">{formatContributionPoints(region.contribution_points)}</td>
                  <td className="xai-num">{formatAreaPercent(region.area_ratio)}</td>
                  <td>{formatCentroid(region.centroid_x, region.centroid_y)}</td>
                  <td>{formatBBox(region.bbox)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="muted small lime-regions-note">
        Aire&nbsp;: part de l’image occupée par la région. Centroïde et boîte englobante sont exprimés
        en pixels du crop. Ces mesures décrivent le découpage, pas un défaut.
      </p>
    </section>
  );
}
