import { classNames, formatPercent } from '../lib/format';

export function ProgressBar({
  value,
  tone = 'info',
  animated = false,
  showValue = false,
  label,
}: {
  value: number;
  tone?: 'info' | 'success' | 'warning' | 'danger';
  animated?: boolean;
  showValue?: boolean;
  label?: string;
}) {
  const clamped = Math.min(100, Math.max(0, Number.isFinite(value) ? value : 0));
  return (
    <div className="progress">
      <div
        className={classNames('progress__track', `progress__track--${tone}`)}
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(clamped)}
        aria-label={label ?? 'Progression'}
      >
        <div
          className={classNames('progress__fill', animated && 'progress__fill--animated')}
          style={{ width: `${clamped}%` }}
        />
      </div>
      {showValue ? <span className="progress__value">{formatPercent(clamped, 0)}</span> : null}
    </div>
  );
}
