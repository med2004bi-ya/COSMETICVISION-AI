import { useState } from 'react';
import { assetUrl } from '../api/client';
import type { ProductInspection } from '../api/types';
import { formatInteger } from '../lib/format';
import { defectLabel, rankDefects } from '../lib/labels';
import type { ThresholdValues } from '../lib/thresholds';
import { MockBadge, SeverityBadge, SourceBadge, VerdictBadge } from './Badges';
import { ScoreBars } from './ScoreBars';

export function CropImage({
  cropUrl,
  alt,
  className,
}: {
  cropUrl: string | null;
  alt: string;
  className?: string;
}) {
  const [failed, setFailed] = useState(false);
  const url = assetUrl(cropUrl);

  if (!url || failed) {
    return (
      <div className={`crop-fallback ${className ?? ''}`}>
        <span className="crop-fallback__icon" aria-hidden="true">
          ⌀
        </span>
        <span>{url ? 'Image indisponible' : 'Aucun crop acceptable'}</span>
      </div>
    );
  }

  return (
    <img
      className={className ?? 'crop-img'}
      src={url}
      alt={alt}
      loading="lazy"
      decoding="async"
      onError={() => setFailed(true)}
    />
  );
}

export function ProductCard({
  product,
  thresholds,
  onOpen,
}: {
  product: ProductInspection;
  thresholds: ThresholdValues | null;
  onOpen: (product: ProductInspection) => void;
}) {
  const topKeys = rankDefects(product.defect_scores, 3).map((item) => item.key);
  const defects = product.detected_defects.slice(0, 4);
  const extraDefects = product.detected_defects.length - defects.length;

  return (
    <article className={`product-card product-card--${product.verdict}`}>
      <button
        type="button"
        className="product-card__thumb"
        onClick={() => onOpen(product)}
        aria-label={`Voir le détail du flacon ${product.track_id}`}
      >
        <CropImage
          cropUrl={product.crop_url}
          alt={`Meilleur crop du flacon pisté n°${product.track_id}`}
          className="product-card__img"
        />
        <span className="product-card__track">Flacon #{product.track_id}</span>
        {product.is_mock ? <span className="product-card__mock">SIMULÉ</span> : null}
      </button>

      <div className="product-card__body">
        <div className="product-card__top">
          <VerdictBadge verdict={product.verdict} size="sm" />
          <SeverityBadge severity={product.severity} />
        </div>

        <div className="product-card__meta">
          <span>
            Image #{formatInteger(product.frame_number)} · t = {product.timestamp_seconds.toFixed(1)} s
          </span>
          <span>Confiance YOLO {Math.round(product.yolo_confidence * 100)} %</span>
        </div>

        {defects.length > 0 ? (
          <div className="product-card__defects">
            {defects.map((key) => (
              <span key={key} className="chip chip--defect">
                {defectLabel(key)}
              </span>
            ))}
            {extraDefects > 0 ? <span className="chip">+{extraDefects}</span> : null}
          </div>
        ) : (
          <p className="product-card__no-defect">
            {product.verdict === 'CONFORME'
              ? 'Aucun défaut retenu.'
              : 'Aucun défaut nommé — vérification manuelle.'}
          </p>
        )}

        <ScoreBars
          scores={product.defect_scores}
          thresholds={thresholds}
          keys={topKeys}
        />

        <div className="product-card__footer">
          <div className="product-card__chips">
            <SourceBadge source={product.decision_source} />
            {product.is_mock ? <MockBadge compact /> : null}
          </div>
          <button type="button" className="btn btn--small btn--ghost" onClick={() => onOpen(product)}>
            Détails
          </button>
        </div>
      </div>
    </article>
  );
}
