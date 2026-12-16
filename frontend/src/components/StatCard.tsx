import type { ReactNode } from 'react';
import { classNames } from '../lib/format';

export function StatCard({
  label,
  value,
  hint,
  tone = 'neutral',
  icon,
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  tone?: 'neutral' | 'success' | 'danger' | 'warning' | 'info';
  icon?: ReactNode;
}) {
  return (
    <article className={classNames('stat-card', `stat-card--${tone}`)}>
      <div className="stat-card__head">
        <span className="stat-card__label">{label}</span>
        {icon ? (
          <span className="stat-card__icon" aria-hidden="true">
            {icon}
          </span>
        ) : null}
      </div>
      <div className="stat-card__value">{value}</div>
      {hint ? <div className="stat-card__hint">{hint}</div> : null}
    </article>
  );
}
