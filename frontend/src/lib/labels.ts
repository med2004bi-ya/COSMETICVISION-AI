import type {
  BatchStatus,
  GeminiMode,
  ProgressStage,
  Severity,
  Verdict,
} from '../api/types.ts';

// Verdict codes intentionally stay in French and uppercase (backend contract).
export const VERDICT_LABELS: Record<Verdict, string> = {
  CONFORME: 'Conforme',
  NON_CONFORME: 'Non conforme',
  A_VERIFIER: 'À vérifier',
};

export const VERDICT_DESCRIPTIONS: Record<Verdict, string> = {
  CONFORME: 'Aucun défaut fiable détecté sur le meilleur crop.',
  NON_CONFORME: 'Au moins un défaut dépasse le seuil de non-conformité.',
  A_VERIFIER: 'Décision incertaine ou analyse impossible : contrôle humain requis.',
};

export const SEVERITY_LABELS: Record<Severity, string> = {
  NONE: 'Aucune',
  LOW: 'Faible',
  MEDIUM: 'Moyenne',
  HIGH: 'Élevée',
};

export const BATCH_STATUS_LABELS: Record<BatchStatus, string> = {
  PENDING: 'En attente',
  PROCESSING: 'En cours',
  COMPLETED: 'Terminé',
  FAILED: 'Échec',
};

export const STAGE_LABELS: Record<ProgressStage, string> = {
  queued: 'En file d’attente',
  analyzing: 'Analyse vidéo',
  deciding: 'Décision IA',
  completed: 'Inspection terminée',
  failed: 'Inspection en échec',
};

export const GEMINI_MODE_LABELS: Record<GeminiMode, string> = {
  mock: 'Simulation',
  live: 'Gemini live',
  unconfigured: 'Non configuré',
};

export const DECISION_SOURCE_LABELS: Record<'gemini' | 'fallback', string> = {
  gemini: 'Gemini',
  fallback: 'Repli sécurisé',
};

export const DEFECT_LABELS: Record<string, string> = {
  scratches_cracks: 'Rayures & fissures',
  deformation: 'Déformation',
  cap_closure: 'Bouchon & fermeture',
  label_damage: 'Étiquette',
  stains: 'Taches',
  leakage: 'Fuite',
  image_clarity_insufficient: 'Netteté insuffisante',
};

export const DEFECT_KEYS = [
  'scratches_cracks',
  'deformation',
  'cap_closure',
  'label_damage',
  'stains',
  'leakage',
] as const;

export const CLARITY_KEY = 'image_clarity_insufficient';

export function defectLabel(key: string): string {
  return DEFECT_LABELS[key] ?? key;
}

export interface RankedDefect {
  key: string;
  label: string;
  probability: number;
  confidence: number;
}

export function rankDefects(
  scores: Record<string, { probability: number; confidence: number }>,
  limit = 3,
): RankedDefect[] {
  return Object.entries(scores)
    .filter(([, score]) => Number.isFinite(score?.probability))
    .map(([key, score]) => ({
      key,
      label: defectLabel(key),
      probability: score.probability,
      confidence: score.confidence,
    }))
    .sort((a, b) => b.probability - a.probability)
    .slice(0, limit);
}
