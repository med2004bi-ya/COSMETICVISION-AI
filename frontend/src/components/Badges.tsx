import type { ReactNode } from 'react';
import type {
  BatchStatus,
  GeminiMode,
  Severity,
  Verdict,
} from '../api/types';
import { classNames } from '../lib/format';
import {
  BATCH_STATUS_LABELS,
  GEMINI_MODE_LABELS,
  SEVERITY_LABELS,
  VERDICT_DESCRIPTIONS,
  VERDICT_LABELS,
} from '../lib/labels';

export function VerdictBadge({
  verdict,
  size = 'md',
}: {
  verdict: Verdict;
  size?: 'sm' | 'md' | 'lg';
}) {
  return (
    <span
      className={classNames('badge', `badge--verdict-${verdict}`, `badge--${size}`)}
      title={VERDICT_DESCRIPTIONS[verdict]}
    >
      <span className="badge__dot" aria-hidden="true" />
      {VERDICT_LABELS[verdict]}
      <span className="badge__code">{verdict}</span>
    </span>
  );
}

export function SeverityBadge({ severity }: { severity: Severity }) {
  return (
    <span className={classNames('chip', `chip--severity-${severity}`)}>
      Gravité&nbsp;: {SEVERITY_LABELS[severity]}
    </span>
  );
}

export function StatusBadge({ status }: { status: BatchStatus }) {
  const active = status === 'PENDING' || status === 'PROCESSING';
  return (
    <span className={classNames('badge', `badge--status-${status}`)}>
      {active ? <span className="spinner spinner--xs" aria-hidden="true" /> : <span className="badge__dot" aria-hidden="true" />}
      {BATCH_STATUS_LABELS[status]}
    </span>
  );
}

export function MockBadge({ compact = false }: { compact?: boolean }) {
  return (
    <span
      className={classNames('chip', 'chip--mock', compact && 'chip--compact')}
      title="Résultats SIMULÉS (GEMINI_MOCK_MODE=true) : aucune API Gemini n’a été appelée."
    >
      {compact ? 'SIMULÉ' : 'Résultats simulés'}
    </span>
  );
}

export function ModeBadge({ mode }: { mode: GeminiMode }) {
  return (
    <span className={classNames('chip', `chip--mode-${mode}`)}>
      <span className="chip__dot" aria-hidden="true" />
      {GEMINI_MODE_LABELS[mode]}
    </span>
  );
}

export function SourceBadge({ source }: { source: 'gemini' | 'fallback' }) {
  return (
    <span
      className={classNames('chip', source === 'gemini' ? 'chip--source-gemini' : 'chip--source-fallback')}
      title={
        source === 'gemini'
          ? 'Verdict issu de l’analyse Gemini du meilleur crop.'
          : 'Analyse Gemini indisponible : verdict A_VERIFIER par repli sécurisé.'
      }
    >
      {source === 'gemini' ? 'Gemini' : 'Repli sécurisé'}
    </span>
  );
}

export function Tag({ children, tone = 'neutral' }: { children: ReactNode; tone?: 'neutral' | 'info' | 'danger' }) {
  return <span className={classNames('chip', `chip--tag-${tone}`)}>{children}</span>;
}
