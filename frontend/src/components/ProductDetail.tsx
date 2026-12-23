import { useEffect, useRef, useState } from 'react';
import { assetUrl } from '../api/client';
import type { ProductInspection } from '../api/types';
import { classNames, formatInteger } from '../lib/format';
import { CLARITY_KEY, DEFECT_KEYS, defectLabel } from '../lib/labels';
import type { ThresholdValues } from '../lib/thresholds';
import { MockBadge, SeverityBadge, SourceBadge, VerdictBadge } from './Badges';
import { CropImage } from './ProductCard';
import { ScoreBars } from './ScoreBars';
import { Notice } from './States';
import { XaiPanel } from './XaiPanel';
import { openProductChat } from './ChatWidget';

function formatRatioPercent(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return '—';
  return `${Math.round(value * 100)} %`;
}

/**
 * `sharpness_score` is the raw variance of the Laplacian returned by the
 * backend (not a 0..1 ratio), so it is shown as a plain number instead of a
 * percentage. `visibility_score` and `yolo_confidence` are 0..1 ratios.
 */
function formatSharpness(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return '—';
  return value.toLocaleString('fr-FR', {
    maximumFractionDigits: value >= 100 ? 0 : 2,
  });
}

export function ProductDetail({
  product,
  thresholds,
  onClose,
}: {
  product: ProductInspection | null;
  thresholds: ThresholdValues | null;
  onClose: () => void;
}) {
  const closeRef = useRef<HTMLButtonElement>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const isOpen = product !== null;
  const [activeTab, setActiveTab] = useState<'summary' | 'xai'>('summary');

  // Switching product or closing the dialog always returns to the summary tab;
  // the XAI tab fetches its own data lazily and starts fresh on each product.
  useEffect(() => {
    setActiveTab('summary');
  }, [product?.id]);

  // Only re-run when the dialog opens/closes so that refreshing product data
  // while the dialog is open never leaves the page scroll locked.
  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onCloseRef.current();
    };
    document.addEventListener('keydown', onKeyDown);
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    closeRef.current?.focus();
    return () => {
      document.removeEventListener('keydown', onKeyDown);
      document.body.style.overflow = previousOverflow;
    };
  }, [isOpen]);

  if (!product) return null;

  const cropUrl = assetUrl(product.crop_url);
  const orderedKeys = [...DEFECT_KEYS, CLARITY_KEY];
  const knownKeys = new Set<string>(orderedKeys);
  const extraKeys = Object.keys(product.defect_scores).filter((key) => !knownKeys.has(key));

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <div
        className="modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="product-detail-title"
        onClick={(event) => event.stopPropagation()}
      >
        <header className="modal__header">
          <div>
            <p className="eyebrow">Détail du flacon</p>
            <h2 id="product-detail-title">Flacon #{product.track_id}</h2>
          </div>
          <div className="modal__header-actions">
            <VerdictBadge verdict={product.verdict} size="lg" />
            <button
              ref={closeRef}
              type="button"
              className="icon-btn"
              onClick={onClose}
              aria-label="Fermer le détail"
            >
              ✕
            </button>
          </div>
        </header>

        <div
          className="detail-tabs"
          role="tablist"
          aria-label="Sections du détail du flacon"
        >
          <button
            type="button"
            role="tab"
            id="product-detail-tab-summary"
            aria-selected={activeTab === 'summary'}
            aria-controls="product-detail-panel-summary"
            className={classNames('detail-tab', activeTab === 'summary' && 'detail-tab--active')}
            onClick={() => setActiveTab('summary')}
          >
            Synthèse
          </button>
          <button
            type="button"
            role="tab"
            id="product-detail-tab-xai"
            aria-selected={activeTab === 'xai'}
            aria-controls="product-detail-panel-xai"
            className={classNames('detail-tab', activeTab === 'xai' && 'detail-tab--active')}
            onClick={() => setActiveTab('xai')}
          >
            Explication XAI
          </button>
        </div>

        {activeTab === 'summary' ? (
          <div
            className="modal__body"
            role="tabpanel"
            id="product-detail-panel-summary"
            aria-labelledby="product-detail-tab-summary"
          >
          <div className="detail-media">
            <div className="detail-crop">
              <CropImage
                cropUrl={product.crop_url}
                alt={`Meilleur crop du flacon n°${product.track_id}`}
                className="detail-crop__img"
              />
            </div>
            {cropUrl ? (
              <a className="btn btn--small btn--ghost" href={cropUrl} target="_blank" rel="noreferrer">
                Ouvrir le crop en plein format
              </a>
            ) : null}
            <p className="muted detail-media__note">
              Le crop est la meilleure image retenue pour ce flacon. YOLO localise le flacon&nbsp;;
              les défauts sont évalués par Gemini sur cette image.
            </p>
          </div>

          <div className="detail-content">
            {product.is_mock ? (
              <Notice tone="mock" title="Résultats simulés (SIMULATED)">
                Le mode simulation est actif&nbsp;: ce verdict provient d’une réponse simulée et non
                d’une prédiction réelle de l’API Gemini.
              </Notice>
            ) : null}

            {product.decision_source === 'fallback' ? (
              <Notice tone="warning" title="Repli sécurisé — contrôle humain requis">
                L’analyse Gemini n’a pas pu être exploitée pour ce flacon. Il est classé{' '}
                <strong>A_VERIFIER</strong> par sécurité.
                {product.gemini_error_code ? (
                  <>
                    {' '}
                    Code&nbsp;: <code>{product.gemini_error_code}</code>
                  </>
                ) : null}
              </Notice>
            ) : null}

            <button
  type="button"
  className="btn btn--primary"
  onClick={() => {
    openProductChat(product.batch_id, product.track_id);
  }}
>
  Questionner ce flacon
</button>

            <div className="detail-badges">
              <SeverityBadge severity={product.severity} />
              <SourceBadge source={product.decision_source} />
              {product.is_mock ? <MockBadge compact /> : null}
            </div>

            <dl className="meta-grid">
              <div>
                <dt>Piste (track)</dt>
                <dd>#{product.track_id}</dd>
              </div>
              <div>
                <dt>Image</dt>
                <dd>#{formatInteger(product.frame_number)}</dd>
              </div>
              <div>
                <dt>Horodatage</dt>
                <dd>{product.timestamp_seconds.toFixed(2)} s</dd>
              </div>
              <div>
                <dt>Confiance YOLO</dt>
                <dd>{formatRatioPercent(product.yolo_confidence)}</dd>
              </div>
              <div>
                <dt>Netteté (var. Laplacien)</dt>
                <dd>{formatSharpness(product.sharpness_score)}</dd>
              </div>
              <div>
                <dt>Visibilité du crop</dt>
                <dd>{formatRatioPercent(product.visibility_score)}</dd>
              </div>
              <div>
                <dt>Source de décision</dt>
                <dd>{product.decision_source === 'gemini' ? 'Gemini' : 'Repli sécurisé'}</dd>
              </div>
              <div>
                <dt>Code d’erreur Gemini</dt>
                <dd>{product.gemini_error_code ?? '—'}</dd>
              </div>
            </dl>

            <section className="detail-section">
              <h3>Scores par question</h3>
              <p className="muted detail-section__hint">
                Probabilité que chaque condition soit vraie, d’après la réponse Gemini (7 questions
                posées en une requête par flacon).{' '}
                {thresholds
                  ? `Repères\u00a0: vérification ≥ ${Math.round(
                      thresholds.defect_verifier_threshold * 100,
                    )} %, non-conformité ≥ ${Math.round(
                      thresholds.defect_non_conforme_threshold * 100,
                    )} %, netteté insuffisante ≥ ${Math.round(
                      thresholds.clarity_insufficient_threshold * 100,
                    )} %.`
                  : 'Seuils de décision indisponibles (paramètres du backend non chargés) : seules les probabilités brutes sont affichées.'}
              </p>
              <ScoreBars
                scores={product.defect_scores}
                thresholds={thresholds}
                keys={[...orderedKeys, ...extraKeys]}
                showThresholds={thresholds !== null}
                showConfidence
              />
            </section>

            <section className="detail-section">
              <h3>Défauts retenus</h3>
              {product.detected_defects.length > 0 ? (
                <div className="detail-defects">
                  {product.detected_defects.map((key) => (
                    <span key={key} className="chip chip--defect chip--md">
                      {defectLabel(key)}
                    </span>
                  ))}
                </div>
              ) : (
                <p className="muted">Aucun défaut retenu pour ce flacon.</p>
              )}
            </section>

            <section className="detail-section">
              <h3>Justification de la décision</h3>
              {product.decision_reasons.length > 0 ? (
                <ol className="reason-list">
                  {product.decision_reasons.map((reason, index) => (
                    <li key={`${index}-${reason}`}>{reason}</li>
                  ))}
                </ol>
              ) : (
                <p className="muted">Aucune justification fournie.</p>
              )}
            </section>
          </div>
        </div>
        ) : (
          <div
            role="tabpanel"
            id="product-detail-panel-xai"
            aria-labelledby="product-detail-tab-xai"
          >
            <XaiPanel key={product.id} product={product} />
          </div>
        )}
      </div>
    </div>
  );
}
