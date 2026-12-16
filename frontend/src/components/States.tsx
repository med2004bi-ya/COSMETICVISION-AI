import type { ReactNode } from 'react';
import type { ApiError } from '../api/client';
import { classNames } from '../lib/format';

export function Spinner({ label }: { label?: string }) {
  return (
    <span className="spinner-wrap" role="status">
      <span className="spinner" aria-hidden="true" />
      {label ? <span>{label}</span> : null}
    </span>
  );
}

export function LoadingPanel({ label = 'Chargement…' }: { label?: string }) {
  return (
    <div className="panel state-panel" role="status" aria-live="polite">
      <span className="spinner" aria-hidden="true" />
      <p>{label}</p>
    </div>
  );
}

export function ErrorPanel({
  error,
  title = 'Une erreur est survenue',
  onRetry,
}: {
  error: ApiError;
  title?: string;
  onRetry?: () => void;
}) {
  const isNotFound = error.status === 404;
  return (
    <div className="panel state-panel state-panel--error" role="alert">
      <div className="state-panel__icon" aria-hidden="true">
        !
      </div>
      <h2>{isNotFound ? 'Ressource introuvable' : title}</h2>
      <p>{error.message}</p>
      <p className="state-panel__meta">
        Code&nbsp;: <code>{error.code}</code>
        {error.status > 0 ? (
          <>
            {' '}
            · HTTP <code>{error.status}</code>
          </>
        ) : null}
      </p>
      <div className="state-panel__actions">
        {onRetry ? (
          <button type="button" className="btn btn--primary" onClick={onRetry}>
            Réessayer
          </button>
        ) : null}
        {isNotFound ? (
          <a className="btn btn--ghost" href="#/history">
            Retour à l’historique
          </a>
        ) : null}
      </div>
    </div>
  );
}

export function EmptyPanel({
  title,
  children,
  action,
}: {
  title: string;
  children?: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="panel state-panel state-panel--empty">
      <div className="state-panel__icon" aria-hidden="true">
        ◌
      </div>
      <h2>{title}</h2>
      {children ? <p>{children}</p> : null}
      {action ? <div className="state-panel__actions">{action}</div> : null}
    </div>
  );
}

export function Notice({
  tone = 'info',
  title,
  children,
  className,
}: {
  tone?: 'info' | 'warning' | 'danger' | 'success' | 'mock';
  title?: string;
  children?: ReactNode;
  className?: string;
}) {
  return (
    <div className={classNames('notice', `notice--${tone}`, className)} role={tone === 'danger' ? 'alert' : 'note'}>
      {title ? <strong className="notice__title">{title}</strong> : null}
      {children ? <div className="notice__body">{children}</div> : null}
    </div>
  );
}
