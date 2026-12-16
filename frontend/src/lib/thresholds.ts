// Runtime decision thresholds: client-side validation mirroring the backend
// rules (each value in [0, 1]; verifier threshold must not exceed the
// non-conforming threshold). The backend remains the source of truth.

export interface ThresholdValues {
  defect_non_conforme_threshold: number;
  defect_verifier_threshold: number;
  clarity_insufficient_threshold: number;
}

export const THRESHOLD_FIELDS: ReadonlyArray<{
  key: keyof ThresholdValues;
  label: string;
  help: string;
  step: number;
}> = [
  {
    key: 'defect_non_conforme_threshold',
    label: 'Seuil de non-conformité',
    help: 'Probabilité minimale d’un défaut pour prononcer NON_CONFORME.',
    step: 0.01,
  },
  {
    key: 'defect_verifier_threshold',
    label: 'Seuil de vérification',
    help: 'Probabilité minimale d’un défaut pour exiger une vérification humaine (A_VERIFIER). Doit rester inférieur ou égale au seuil de non-conformité.',
    step: 0.01,
  },
  {
    key: 'clarity_insufficient_threshold',
    label: 'Seuil de netteté insuffisante',
    help: 'Probabilité minimale d’image peu nette pour déclencher A_VERIFIER.',
    step: 0.01,
  },
];

export type ThresholdDraft = Record<keyof ThresholdValues, string>;
export type ThresholdErrors = Partial<Record<keyof ThresholdValues, string>>;

export function toDraft(values: ThresholdValues): ThresholdDraft {
  return {
    defect_non_conforme_threshold: formatThresholdInput(values.defect_non_conforme_threshold),
    defect_verifier_threshold: formatThresholdInput(values.defect_verifier_threshold),
    clarity_insufficient_threshold: formatThresholdInput(values.clarity_insufficient_threshold),
  };
}

export function formatThresholdInput(value: number): string {
  if (!Number.isFinite(value)) return '';
  // Avoid floating point noise such as 0.7500000000000001.
  return String(Math.round(value * 100) / 100);
}

/** Parse a user-entered decimal. Accepts both "0.5" and "0,5". */
export function parseThresholdInput(raw: string): number | null {
  const normalized = raw.trim().replace(',', '.');
  if (!normalized) return null;
  if (!/^[+-]?(\d+\.?\d*|\.\d+)$/.test(normalized)) return null;
  const value = Number(normalized);
  return Number.isFinite(value) ? value : null;
}

export function validateThresholdDraft(draft: ThresholdDraft): {
  errors: ThresholdErrors;
  values: ThresholdValues | null;
} {
  const errors: ThresholdErrors = {};
  const parsed: Partial<ThresholdValues> = {};

  for (const field of THRESHOLD_FIELDS) {
    const raw = draft[field.key];
    const value = parseThresholdInput(raw);
    if (value === null) {
      errors[field.key] = 'Saisissez un nombre décimal (par exemple 0,75).';
      continue;
    }
    if (value < 0 || value > 1) {
      errors[field.key] = 'La valeur doit être comprise entre 0 et 1.';
      continue;
    }
    parsed[field.key] = value;
  }

  const nonConforme = parsed.defect_non_conforme_threshold;
  const verifier = parsed.defect_verifier_threshold;
  if (
    errors.defect_non_conforme_threshold === undefined &&
    errors.defect_verifier_threshold === undefined &&
    nonConforme !== undefined &&
    verifier !== undefined &&
    verifier > nonConforme
  ) {
    errors.defect_verifier_threshold =
      'Le seuil de vérification ne peut pas dépasser le seuil de non-conformité.';
  }

  if (Object.keys(errors).length > 0) return { errors, values: null };
  return {
    errors,
    values: {
      defect_non_conforme_threshold: parsed.defect_non_conforme_threshold as number,
      defect_verifier_threshold: parsed.defect_verifier_threshold as number,
      clarity_insufficient_threshold: parsed.clarity_insufficient_threshold as number,
    },
  };
}

/** Build the POST /api/settings body with only the fields that changed. */
export function buildSettingsUpdate(
  current: ThresholdValues,
  next: ThresholdValues,
): Partial<ThresholdValues> {
  const update: Partial<ThresholdValues> = {};
  for (const field of THRESHOLD_FIELDS) {
    if (next[field.key] !== current[field.key]) {
      update[field.key] = next[field.key];
    }
  }
  return update;
}

export function hasChanges(current: ThresholdValues, next: ThresholdValues): boolean {
  return Object.keys(buildSettingsUpdate(current, next)).length > 0;
}
