// Pure helpers for the Explainable AI (XAI) frontend view.
// No React or DOM dependency: directly testable with Node's test runner.

import type { XaiCriterionResult, XaiEvidenceKind } from '../api/types.ts';
import { formatPercent } from './format.ts';

export type XaiTone = 'ok' | 'warning' | 'danger' | 'neutral';

export interface XaiKeyValueRow {
  label: string;
  value: string;
}

export const SCORE_CAVEAT =
  'P(vrai) et indice de confiance déclarés par l’API ; ce ne sont pas des probabilités calibrées.';

const RESULT_TONES: Record<string, XaiTone> = {
  defaut_confirme: 'danger',
  defaut_a_verifier: 'warning',
  signal_non_confirme: 'warning',
  sous_le_seuil: 'neutral',
  conforme: 'ok',
  qualite_insuffisante: 'warning',
  qualite_acceptable: 'ok',
  non_evalue: 'neutral',
};

export const RESULT_LABELS: Record<string, string> = {
  defaut_confirme: 'Défaut confirmé',
  defaut_a_verifier: 'Défaut à vérifier',
  signal_non_confirme: 'Signal non confirmé',
  sous_le_seuil: 'Sous le seuil de vérification',
  conforme: 'Conforme',
  qualite_insuffisante: 'Qualité d’image insuffisante',
  qualite_acceptable: 'Qualité d’image acceptable',
  non_evalue: 'Non évalué',
};

export function resultLabel(code: string): string {
  return RESULT_LABELS[code] ?? code;
}

export function criterionResultTone(result: string): XaiTone {
  return RESULT_TONES[result] ?? 'neutral';
}

export function formatScoreValue(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return formatPercent(value * 100, 1);
}

export function formatThresholdValue(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return formatPercent(value * 100, 0);
}

export function formatSeconds(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return `${value.toLocaleString('fr-FR', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })} s`;
}

export const EVIDENCE_LABELS: Record<XaiEvidenceKind, string> = {
  original: 'Image originale',
  annotated: 'Frame annotée YOLO',
  crop: 'Crop analysé',
};

const EVIDENCE_REASON_LABELS: Record<string, string> = {
  legacy_xai_not_recorded:
    'Preuve non enregistrée lors de l’inspection (produit antérieur à la XAI).',
  evidence_not_captured: 'Preuve non capturée pour ce produit.',
  file_missing: 'Fichier de preuve introuvable sur le serveur.',
  file_empty: 'Fichier de preuve vide sur le serveur.',
  invalid_evidence_path: 'Chemin de preuve refusé par le contrôle de sécurité.',
  invalid_evidence_kind: 'Type de preuve invalide.',
  no_stored_path: 'Aucun fichier de preuve n’est enregistré pour ce produit.',
  no_acceptable_crop: 'Aucun crop acceptable n’a été sélectionné pour ce flacon.',
  crop_file_missing: 'Le fichier du crop sélectionné est introuvable.',
  bbox_unavailable: 'Boîte YOLO du flacon indisponible pour cette image.',
  invalid_bbox: 'Boîte YOLO du flacon invalide pour cette image.',
  image_write_failed: 'Échec d’enregistrement de l’image de preuve.',
  source_video_not_found: 'Vidéo source introuvable : image non extraite.',
  source_video_unreadable: 'Vidéo source illisible : image non extraite.',
  frame_unavailable: 'Frame analysée indisponible dans la vidéo source.',
};

export function evidenceReasonLabel(reason: string | null | undefined): string {
  if (!reason) return 'Preuve indisponible.';
  return EVIDENCE_REASON_LABELS[reason] ?? `Preuve indisponible (${reason}).`;
}

const QUALITY_REASON_LABELS: Record<string, string> = {
  legacy_xai_not_persisted: 'Données de qualité non enregistrées lors de l’inspection.',
  no_acceptable_crop: 'Aucun crop acceptable : qualité du crop non évaluée.',
  unavailable: 'Données de qualité indisponibles.',
};

export function qualityReasonLabel(reason: string | null | undefined): string {
  if (!reason) return 'Données de qualité indisponibles.';
  return QUALITY_REASON_LABELS[reason] ?? `Données de qualité indisponibles (${reason}).`;
}

const THRESHOLD_SOURCE_LABELS: Record<string, string> = {
  snapshot_at_decision_time: 'Instantané des seuils au moment de la décision.',
  reconstructed_from_stored_reasons:
    'Seuils reconstruits depuis les motifs enregistrés (lecture seule).',
  reconstructed_from_stored_reasons_and_current_settings:
    'Seuils reconstruits depuis les motifs enregistrés et les réglages actuels (lecture seule).',
  unavailable: 'Seuils indisponibles.',
};

export function thresholdSourceLabel(source: string): string {
  return THRESHOLD_SOURCE_LABELS[source] ?? source;
}

const DECISION_SOURCE_LABELS: Record<string, string> = {
  gemini: 'Gemini',
  simulated: 'Simulation (mock)',
  fallback: 'Repli sécurisé',
};

export function decisionSourceLabel(source: string): string {
  return DECISION_SOURCE_LABELS[source] ?? source;
}

const MODEL_MODE_LABELS: Record<string, string> = {
  live: 'Live (API Gemini)',
  mock: 'Simulation (mock)',
  unconfigured: 'Non configuré',
};

export function modelModeLabel(mode: string): string {
  return MODEL_MODE_LABELS[mode] ?? mode;
}

export function buildCriterionThresholdSummary(criterion: XaiCriterionResult): string[] {
  const thresholds = criterion.thresholds ?? {};
  const summary: string[] = [];
  if (typeof thresholds.defect_verifier === 'number') {
    summary.push(`Vérification ≥ ${formatThresholdValue(thresholds.defect_verifier)}`);
  }
  if (typeof thresholds.defect_non_conforme === 'number') {
    summary.push(`Non-conformité ≥ ${formatThresholdValue(thresholds.defect_non_conforme)}`);
  }
  if (typeof thresholds.clarity_insufficient === 'number') {
    summary.push(
      `Qualité insuffisante ≥ ${formatThresholdValue(thresholds.clarity_insufficient)}`,
    );
  }
  return summary;
}

export function splitExplanation(text: string): string[] {
  return text
    .split(/\n\s*\n/)
    .map((paragraph) => paragraph.trim())
    .filter(Boolean);
}

export function formatTraceValue(value: unknown): string {
  if (value === null || value === undefined) return '—';
  if (typeof value === 'boolean') return value ? 'Oui' : 'Non';
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return '—';
    return value.toLocaleString('fr-FR', { maximumFractionDigits: 4 });
  }
  if (typeof value === 'string') return value;
  if (Array.isArray(value)) {
    if (value.length === 0) return 'Aucun';
    return value.map((item) => formatTraceValue(item)).join(', ');
  }
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

type CropQualityFormat = 'ratio' | 'percent' | 'boolean' | 'list' | 'px' | 'number';

const CROP_QUALITY_FIELDS: ReadonlyArray<{
  key: string;
  label: string;
  format: CropQualityFormat;
}> = [
  { key: 'quality_score', label: 'Score qualité du crop', format: 'ratio' },
  { key: 'sharpness_score', label: 'Netteté relative', format: 'percent' },
  { key: 'area_ratio', label: 'Surface relative du flacon', format: 'percent' },
  { key: 'acceptable', label: 'Crop acceptable', format: 'boolean' },
  { key: 'rejection_reasons', label: 'Motifs de rejet', format: 'list' },
  { key: 'width', label: 'Largeur du crop', format: 'px' },
  { key: 'height', label: 'Hauteur du crop', format: 'px' },
];

function formatCropQualityValue(value: unknown, format: CropQualityFormat): string {
  switch (format) {
    case 'ratio':
    case 'percent': {
      if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
      return formatPercent(value * 100, 1);
    }
    case 'boolean':
      return typeof value === 'boolean' ? (value ? 'Oui' : 'Non') : formatTraceValue(value);
    case 'list':
      if (Array.isArray(value)) {
        return value.length === 0 ? 'Aucun' : value.map((item) => String(item)).join(', ');
      }
      return formatTraceValue(value);
    case 'px':
      if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
      return `${value.toLocaleString('fr-FR')} px`;
    case 'number':
      return formatTraceValue(value);
  }
}

export function cropQualityRows(
  raw: Record<string, unknown> | null | undefined,
): XaiKeyValueRow[] {
  if (!raw || typeof raw !== 'object') return [];
  const rows: XaiKeyValueRow[] = [];
  for (const field of CROP_QUALITY_FIELDS) {
    if (!(field.key in raw)) continue;
    const value = raw[field.key];
    if (value === null || value === undefined) continue;
    rows.push({
      label: field.label,
      value: formatCropQualityValue(value, field.format),
    });
  }
  return rows;
}
