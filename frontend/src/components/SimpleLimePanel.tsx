import { useEffect, useState } from 'react';
import { assetUrl } from '../api/client';
import { getLimeStatus } from '../api/endpoints';
import type { LimeStatusResponse } from '../api/types';

type Props = {
  batchId: number;
  trackId: number;
};

export function SimpleLimePanel({ batchId, trackId }: Props) {
  const [status, setStatus] = useState<LimeStatusResponse | null>(null);
  const [selected, setSelected] = useState('');
  const [error, setError] = useState(false);

  useEffect(() => {
    const controller = new AbortController();

    setStatus(null);
    setSelected('');
    setError(false);

    getLimeStatus(batchId, trackId, controller.signal)
      .then((data) => {
        if (controller.signal.aborted) return;

        setStatus(data);

        const first = data.explanations.find((item) => item.is_live);
        setSelected(first?.criterion ?? '');
      })
      .catch(() => {
        if (!controller.signal.aborted) setError(true);
      });

    return () => controller.abort();
  }, [batchId, trackId]);

  if (error) {
    return <p>Impossible de charger l’explication visuelle.</p>;
  }

  if (!status) {
    return <p>Chargement des cartes LIME…</p>;
  }

  const available = status.explanations.filter((item) => item.is_live);
  const explanation = available.find((item) => item.criterion === selected);
  const imageUrl = assetUrl(explanation?.heatmap_url);

  return (
    <section className="simple-xai__card">
      <h3>Explication visuelle LIME</h3>

      <p className="simple-xai__note">
        Cette carte montre les régions qui semblent influencer
        le score du critère sélectionné.
      </p>

      {!status.available && available.length === 0 && (
        <p>LIME est actuellement indisponible pour ce flacon.</p>
      )}

      {available.length === 0 ? (
        <p>
          Aucune carte réelle enregistrée. Ouvre les détails
          techniques pour générer une explication LIME.
        </p>
      ) : (
        <>
          <label>
            Critère à afficher
            <select
              value={selected}
              onChange={(event) => setSelected(event.target.value)}
            >
              {available.map((item) => (
                <option key={item.id} value={item.criterion}>
                  {item.criterion_label}
                </option>
              ))}
            </select>
          </label>

          {explanation && (
            <>
              <p>
                Score Gemini{' '}
                <strong>
                  {explanation.reference_score_points.toLocaleString(
                    'fr-FR',
                    { maximumFractionDigits: 1 },
                  )} points
                </strong>
              </p>

              {imageUrl ? (
                <figure className="simple-lime__figure">
                  <img
                    src={imageUrl}
                    alt={`Carte LIME pour ${explanation.criterion_label}`}
                  />
                  <figcaption>Carte des influences locales</figcaption>
                </figure>
              ) : (
                <p>Carte visuelle indisponible.</p>
              )}

              <p className="simple-xai__note">
                Les couleurs représentent des influences estimées
                sur le score. Elles ne prouvent pas la présence
                d’un défaut dans une zone.
              </p>
            </>
          )}
        </>
      )}
    </section>
  );
}