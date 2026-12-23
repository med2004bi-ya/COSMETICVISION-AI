import { SimpleLimePanel } from './SimpleLimePanel';
import type { ProductXaiResponse } from '../api/types';
import { assetUrl } from '../api/client';
import { VerdictBadge } from './Badges';

export function SimpleXaiPanel({
  data,
}: {
  data: ProductXaiResponse;
}) {
  const crop = data.evidence_images.crop;
  const imageUrl = crop.available ? assetUrl(crop.image_url) : null;

  return (
    <div className="simple-xai">
      <section className="simple-xai__card">
        <h3>Résultat du contrôle</h3>

        <VerdictBadge verdict={data.verdict} size="lg" />

        {data.model_information.is_mock && (
          <p>Résultats simulés pour démonstration.</p>
        )}

        <div className="simple-xai__overview">
          {imageUrl && (
            <img src={imageUrl} alt="Flacon analysé" />
          )}

          <div>
            <h4>Pourquoi ce verdict ?</h4>

            {data.decision_reasons.length > 0 ? (
              <ul>
                {data.decision_reasons.map((reason, index) => (
                  <li key={index}>{reason.text_fr}</li>
                ))}
              </ul>
            ) : (
              <p>Aucun motif disponible.</p>
            )}
          </div>
        </div>
      </section>

      <section className="simple-xai__card">
        <h3>Comment fonctionne le contrôle ?</h3>

        <div className="simple-xai__steps">
          {[
            ['1', 'Localisation', 'YOLO repère le flacon.'],
            ['2', 'Analyse', 'Gemini évalue les défauts visibles.'],
            ['3', 'Décision', 'Les scores sont comparés aux seuils.'],
            ['4', 'Verdict', 'Le système classe le flacon.'],
          ].map(([number, title, description]) => (
            <div className="simple-xai__step" key={number}>
              <span>{number}</span>
              <strong>{title}</strong>
              <p>{description}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="simple-xai__card">
        <h3>Résultats des critères</h3>

        <div className="simple-xai__table">
          <table>
            <thead>
              <tr>
                <th>Critère</th>
                <th>Score</th>
                <th>Résultat</th>
              </tr>
            </thead>

            <tbody>
              {data.criteria_results.map((criterion) => (
                <tr key={criterion.key}>
                  <td>{criterion.label}</td>
                  <td>
                    {criterion.available &&
                    criterion.probability !== null
                      ? `${(criterion.probability * 100).toFixed(1)} pts`
                      : '—'}
                  </td>
                  <td>{criterion.result_label}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <p className="simple-xai__note">
          Les scores sont des indications du modèle et ne
          constituent pas des probabilités calibrées.
        </p>
      </section>

      <section className="simple-xai__card">
        <h3>Comprendre les images</h3>

        <p>
          YOLO localise le flacon. Gemini évalue les critères
          visuels. LIME permet d’explorer les zones qui influencent
          localement les scores.
        </p>

        <p className="simple-xai__note">
          Pour consulter les cartes LIME, ouvre les détails
          techniques. Leur génération peut consommer des appels API.
        </p>
      </section>
      <SimpleLimePanel
  key={`${data.batch_id}:${data.track_id}`}
  batchId={data.batch_id}
  trackId={data.track_id}
/>
    </div>
  );
}