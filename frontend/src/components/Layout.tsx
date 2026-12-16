import type { ReactNode } from 'react';
import type { Route } from '../lib/router';
import { classNames } from '../lib/format';
import { GEMINI_MODE_LABELS } from '../lib/labels';
import { useAppContext } from '../state/AppContext';

interface NavItem {
  href: string;
  label: string;
  shortLabel: string;
  activeOn: Route['name'][];
  icon: ReactNode;
}

const NAV_ITEMS: NavItem[] = [
  {
    href: '#/',
    label: 'Tableau de bord',
    shortLabel: 'Tableau',
    activeOn: ['dashboard'],
    icon: (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <rect x="3" y="3" width="7" height="9" rx="1.5" />
        <rect x="14" y="3" width="7" height="5" rx="1.5" />
        <rect x="14" y="12" width="7" height="9" rx="1.5" />
        <rect x="3" y="16" width="7" height="5" rx="1.5" />
      </svg>
    ),
  },
  {
    href: '#/upload',
    label: 'Nouvelle inspection',
    shortLabel: 'Inspecter',
    activeOn: ['upload'],
    icon: (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M12 16V4m0 0-4.5 4.5M12 4l4.5 4.5" fill="none" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
        <path d="M4 16v2.5A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5V16" fill="none" strokeWidth="1.8" strokeLinecap="round" />
      </svg>
    ),
  },
  {
    href: '#/history',
    label: 'Historique',
    shortLabel: 'Historique',
    activeOn: ['history'],
    icon: (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <circle cx="12" cy="12" r="8.5" fill="none" strokeWidth="1.8" />
        <path d="M12 7.5V12l3 2" fill="none" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    ),
  },
  {
    href: '#/settings',
    label: 'Paramètres',
    shortLabel: 'Paramètres',
    activeOn: ['settings'],
    icon: (
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M4 7h9m4 0h3M4 17h3m4 0h9M4 12h16" fill="none" strokeWidth="1.8" strokeLinecap="round" />
        <circle cx="15" cy="7" r="2.2" fill="none" strokeWidth="1.8" />
        <circle cx="9" cy="17" r="2.2" fill="none" strokeWidth="1.8" />
      </svg>
    ),
  },
];

function BrandMark() {
  return (
    <span className="brand-mark" aria-hidden="true">
      <svg viewBox="0 0 64 64">
        <rect width="64" height="64" rx="14" className="brand-mark__bg" />
        <path
          d="M27 12h10v7l5 8v20a5 5 0 0 1-5 5H27a5 5 0 0 1-5-5V27l5-8z"
          fill="none"
          className="brand-mark__stroke"
          strokeWidth="3.5"
          strokeLinejoin="round"
        />
        <circle cx="44" cy="45" r="8" className="brand-mark__bg" />
        <circle cx="44" cy="45" r="7" fill="none" className="brand-mark__ok" strokeWidth="3" />
        <path
          d="m41 45 2 2 4-4"
          fill="none"
          className="brand-mark__ok"
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    </span>
  );
}

function ConnectionStatus() {
  const { health, healthError, healthLoading } = useAppContext();

  if (healthLoading && !health) {
    return (
      <div className="conn-status conn-status--pending">
        <span className="conn-status__dot" aria-hidden="true" />
        <span>Connexion…</span>
      </div>
    );
  }

  if (healthError || !health) {
    return (
      <div className="conn-status conn-status--offline" title={healthError?.message}>
        <span className="conn-status__dot" aria-hidden="true" />
        <span>API hors ligne</span>
      </div>
    );
  }

  const ok = health.status === 'ok';
  return (
    <div
      className={classNames('conn-status', ok ? 'conn-status--online' : 'conn-status--degraded')}
      title={`Base de données : ${health.database.status} · YOLO : ${health.yolo.available ? 'disponible' : 'indisponible'}`}
    >
      <span className="conn-status__dot" aria-hidden="true" />
      <span>{ok ? 'API connectée' : 'API dégradée'}</span>
    </div>
  );
}

export function Layout({ route, children }: { route: Route; children: ReactNode }) {
  const { health, settings } = useAppContext();
  const geminiMode = health?.gemini.mode ?? settings?.gemini.mode ?? null;
  const version = health?.version ?? settings?.app_version ?? '';

  return (
    <div className="app-shell">
      <a className="skip-link" href="#contenu">
        Aller au contenu
      </a>
      <aside className="sidebar">
        <a className="brand" href="#/" aria-label="CosmeticVision AI — tableau de bord">
          <BrandMark />
          <span className="brand__text">
            <span className="brand__name">CosmeticVision</span>
            <span className="brand__suffix">AI</span>
          </span>
        </a>
        <p className="sidebar__tagline">Inspection visuelle industrielle</p>

        <nav className="nav" aria-label="Navigation principale">
          <ul>
            {NAV_ITEMS.map((item) => {
              const active = item.activeOn.includes(route.name);
              return (
                <li key={item.href}>
                  <a
                    href={item.href}
                    className={classNames('nav__link', active && 'nav__link--active')}
                    aria-current={active ? 'page' : undefined}
                  >
                    <span className="nav__icon">{item.icon}</span>
                    <span className="nav__label">{item.label}</span>
                    <span className="nav__label-short">{item.shortLabel}</span>
                  </a>
                </li>
              );
            })}
          </ul>
        </nav>

        <div className="sidebar__footer">
          <ConnectionStatus />
          {geminiMode ? (
            <div className={classNames('sidebar__mode', `sidebar__mode--${geminiMode}`)}>
              <span className="sidebar__mode-label">Décision IA</span>
              <strong>{GEMINI_MODE_LABELS[geminiMode]}</strong>
              {geminiMode === 'mock' ? (
                <span className="sidebar__mode-note">Résultats simulés</span>
              ) : null}
              {geminiMode === 'unconfigured' ? (
                <span className="sidebar__mode-note">Clé Gemini absente</span>
              ) : null}
            </div>
          ) : null}
          {version ? <p className="sidebar__version">v{version}</p> : null}
        </div>
      </aside>

      <div className="content">
        <main id="contenu" className="page" tabIndex={-1}>
          {children}
        </main>
        <footer className="footer">
          <span>CosmeticVision AI — YOLOv8n + ByteTrack localisent les flacons&nbsp;; les défauts sont évalués sur le meilleur crop par Gemini.</span>
        </footer>
      </div>
    </div>
  );
}
