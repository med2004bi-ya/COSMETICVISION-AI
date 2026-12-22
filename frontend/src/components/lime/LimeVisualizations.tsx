import { useEffect, useState } from 'react';
import { assetUrl } from '../../api/client';
import { classNames, formatInteger } from '../../lib/format';
import {
  LIME_IMAGE_DESCRIPTIONS,
  LIME_IMAGE_LABELS,
  LIME_LEGEND,
  imageUnavailableLabel,
  limePlainDirectionLabel,
  rankedRegions,
  regionMarkerPosition,
} from '../../lib/lime';
import type {
  LimeImage,
  LimeImageCardProps,
  LimeImageKind,
  LimeRegionMarker,
  LimeVisualizationsProps,
} from './lime.types';

const IMAGE_KINDS: LimeImageKind[] = ['original', 'segmentation', 'heatmap', 'overlay'];
const MARKED_KINDS = new Set<LimeImageKind>(['segmentation', 'heatmap', 'overlay']);

function buildMarkers(explanation: LimeVisualizationsProps['explanation']): LimeRegionMarker[] {
  const original = explanation.images.original;
  const segmentation = explanation.images.segmentation;
  const width = original.width ?? segmentation.width;
  const height = original.height ?? segmentation.height;
  if (width === null || height === null) return [];
  const topRegions = explanation.plain_language?.top_regions ?? rankedRegions(explanation);
  const topIds = new Set(topRegions.map((region) => region.superpixel_id));
  const markers: LimeRegionMarker[] = [];
  for (const region of explanation.contributions) {
    const position = regionMarkerPosition(region, width, height);
    if (!position) continue;
    markers.push({
      region,
      leftPercent: position.leftPercent,
      topPercent: position.topPercent,
      isTop: topIds.has(region.superpixel_id),
    });
  }
  return markers;
}

function LimeImageSurface({
  url,
  alt,
  markers,
  showMarkers,
  zoomLabel,
  onZoom,
  onError,
}: {
  url: string;
  alt: string;
  markers: LimeRegionMarker[];
  showMarkers: boolean;
  zoomLabel?: string;
  onZoom?: () => void;
  onError?: () => void;
}) {
  const image = <img src={url} alt={alt} onError={onError} />;
  return (
    <div className="lime-image-surface">
      {onZoom ? (
        <button
          type="button"
          className="lime-image-zoom"
          onClick={onZoom}
          aria-label={zoomLabel ?? 'Agrandir l’image'}
        >
          {image}
        </button>
      ) : (
        image
      )}
      {showMarkers
        ? markers.map((marker) => (
            <span
              key={marker.region.superpixel_id}
              className={classNames(
                'lime-marker',
                `lime-marker--${marker.region.direction}`,
                marker.isTop && 'lime-marker--top',
              )}
              style={{
                left: `${marker.leftPercent}%`,
                top: `${marker.topPercent}%`,
              }}
              title={`Région ${marker.region.superpixel_id} — ${limePlainDirectionLabel(marker.region.direction)}`}
            >
              {marker.region.superpixel_id}
            </span>
          ))
        : null}
    </div>
  );
}

function LimeImageCard({
  image,
  title,
  description,
  trackId,
  criterionLabel,
  markers,
  onZoom,
}: LimeImageCardProps) {
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    setFailed(false);
  }, [image.image_url]);

  const url = image.available ? assetUrl(image.image_url) : null;
  const showImage = Boolean(url) && !failed;
  const showMarkers = showImage && MARKED_KINDS.has(image.kind);

  return (
    <article className="xai-evidence-card lime-image-card">
      <h4>{title}</h4>
      <div className="xai-evidence-card__frame lime-image-card__frame">
        {showImage && url ? (
          <LimeImageSurface
            url={url}
            alt={`${title} — flacon #${trackId}, ${criterionLabel}`}
            markers={markers}
            showMarkers={showMarkers}
            zoomLabel={`Agrandir : ${title}`}
            onZoom={onZoom}
            onError={() => setFailed(true)}
          />
        ) : (
          <div className="xai-evidence-unavailable">
            <span className="xai-evidence-unavailable__icon" aria-hidden="true">
              ⊘
            </span>
            <span>{imageUnavailableLabel(image.available, image.kind)}</span>
          </div>
        )}
      </div>
      {showImage && url ? (
        <div className="xai-evidence-card__actions">
          <button type="button" className="btn btn--small btn--primary" onClick={onZoom}>
            Agrandir
          </button>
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
        {showMarkers ? <span className="chip">Numéros des régions affichés</span> : null}
      </div>
    </article>
  );
}

function LimeLightbox({
  explanation,
  trackId,
  kind,
  markers,
  onClose,
  onNavigate,
}: {
  explanation: LimeVisualizationsProps['explanation'];
  trackId: number;
  kind: LimeImageKind;
  markers: LimeRegionMarker[];
  onClose: () => void;
  onNavigate: (kind: LimeImageKind) => void;
}) {
  const image: LimeImage = explanation.images[kind];
  const title = LIME_IMAGE_LABELS[kind];
  const description = LIME_IMAGE_DESCRIPTIONS[kind];
  const url = image.available ? assetUrl(image.image_url) : null;
  const index = IMAGE_KINDS.indexOf(kind);
  const previous = IMAGE_KINDS[(index - 1 + IMAGE_KINDS.length) % IMAGE_KINDS.length];
  const next = IMAGE_KINDS[(index + 1) % IMAGE_KINDS.length];

  return (
    <div
      className="lime-lightbox"
      role="dialog"
      aria-modal="true"
      aria-label={`Agrandir — ${title}`}
      onClick={onClose}
    >
      <div className="lime-lightbox__panel" onClick={(event) => event.stopPropagation()}>
        <div className="lime-lightbox__head">
          <div>
            <strong>{title}</strong>
            <span className="muted small">
              Flacon #{trackId} · {explanation.criterion_label}
            </span>
          </div>
          <button type="button" className="btn btn--small btn--ghost" onClick={onClose}>
            Fermer
          </button>
        </div>
        <div className="lime-lightbox__body">
          {url ? (
            <LimeImageSurface
              url={url}
              alt={`${title} — flacon #${trackId}, ${explanation.criterion_label}`}
              markers={markers}
              showMarkers={MARKED_KINDS.has(kind)}
            />
          ) : (
            <p className="muted">{imageUnavailableLabel(image.available, kind)}</p>
          )}
        </div>
        <div className="lime-lightbox__foot">
          <button
            type="button"
            className="btn btn--small btn--ghost"
            onClick={() => onNavigate(previous)}
          >
            ← Précédente
          </button>
          <p className="muted small">{description}</p>
          <button
            type="button"
            className="btn btn--small btn--ghost"
            onClick={() => onNavigate(next)}
          >
            Suivante →
          </button>
        </div>
      </div>
    </div>
  );
}

export function LimeVisualizations({ explanation, trackId }: LimeVisualizationsProps) {
  const [lightboxKind, setLightboxKind] = useState<LimeImageKind | null>(null);
  const markers = buildMarkers(explanation);

  useEffect(() => {
    if (!lightboxKind) return;
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setLightboxKind(null);
        return;
      }
      if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
      const index = IMAGE_KINDS.indexOf(lightboxKind);
      const delta = event.key === 'ArrowRight' ? 1 : -1;
      const nextIndex = (index + delta + IMAGE_KINDS.length) % IMAGE_KINDS.length;
      setLightboxKind(IMAGE_KINDS[nextIndex]);
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [lightboxKind]);

  return (
    <section className="lime-level lime-visualizations" aria-labelledby="lime-visualizations-title">
      <h4 id="lime-visualizations-title" className="xai-subtitle">
        Visualisations LIME
      </h4>
      <p className="detail-section__hint">
        Quatre vues complémentaires du même crop&nbsp;: l’image analysée, le découpage en régions,
        la carte des influences et leur superposition. Cliquez sur une image ou sur «&nbsp;Agrandir&nbsp;»
        pour l’afficher en grand.
      </p>
      <div className="lime-image-grid">
        {IMAGE_KINDS.map((kind) => (
          <LimeImageCard
            key={kind}
            image={explanation.images[kind]}
            title={LIME_IMAGE_LABELS[kind]}
            description={LIME_IMAGE_DESCRIPTIONS[kind]}
            trackId={trackId}
            criterionLabel={explanation.criterion_label}
            markers={markers}
            onZoom={() => setLightboxKind(kind)}
          />
        ))}
      </div>
      <div className="lime-legend" aria-label="Légende des contributions LIME">
        {LIME_LEGEND.map((item) => (
          <div key={item.direction} className="lime-legend__item">
            <span
              className={classNames('lime-legend__swatch', `lime-legend__swatch--${item.direction}`)}
              aria-hidden="true"
            />
            <div>
              <strong>{item.label}</strong>
              <span>{item.description}</span>
            </div>
          </div>
        ))}
      </div>
      <p className="lime-legend__note">
        Les couleurs décrivent le sens de la contribution locale au score&nbsp;: elles n’indiquent ni
        une conformité ni la présence certaine d’un défaut.
      </p>
      <p className="xai-caveat xai-caveat--warning">
        Les zones mises en évidence indiquent une sensibilité locale aux perturbations de
        superpixels. Elles ne constituent pas une localisation certaine d’un défaut et ne sont pas
        une preuve causale.
      </p>

      {lightboxKind ? (
        <LimeLightbox
          explanation={explanation}
          trackId={trackId}
          kind={lightboxKind}
          markers={markers}
          onClose={() => setLightboxKind(null)}
          onNavigate={setLightboxKind}
        />
      ) : null}
    </section>
  );
}
