import { ChatWidget } from './components/ChatWidget';
import { useEffect } from 'react';
import { Layout } from './components/Layout';
import { useHashRoute } from './hooks/useHashRoute';
import { routeToHash, type Route } from './lib/router';
import { DashboardPage } from './pages/DashboardPage';
import { HistoryPage } from './pages/HistoryPage';
import { InspectionPage } from './pages/InspectionPage';
import { SettingsPage } from './pages/SettingsPage';
import { UploadPage } from './pages/UploadPage';
import { AppProvider } from './state/AppContext';

function NotFoundPage({ path }: { path: string }) {
  return (
    <div className="panel state-panel state-panel--empty">
      <div className="state-panel__icon" aria-hidden="true">
        ?
      </div>
      <h2>Page introuvable</h2>
      <p>
        L’adresse <code>#{path}</code> ne correspond à aucune page de CosmeticVision AI.
      </p>
      <div className="state-panel__actions">
        <a className="btn btn--primary" href="#/">
          Retour au tableau de bord
        </a>
      </div>
    </div>
  );
}

function renderPage(route: Route) {
  switch (route.name) {
    case 'dashboard':
      return <DashboardPage />;
    case 'upload':
      return <UploadPage />;
    case 'history':
      return <HistoryPage />;
    case 'settings':
      return <SettingsPage />;
    case 'inspection':
      return <InspectionPage key={route.batchId} batchId={route.batchId} />;
    case 'notFound':
      return <NotFoundPage path={route.path} />;
  }
}

function RoutedApp() {
  const route = useHashRoute();
  const routeKey = routeToHash(route);

  useEffect(() => {
    window.scrollTo({ top: 0 });
    if (!window.location.hash) {
      window.history.replaceState(null, '', routeKey);
    }
  }, [routeKey]);

  return (
  <>
    <Layout route={route}>{renderPage(route)}</Layout>
    <ChatWidget />
  </>
);
}

export default function App() {
  return (
    <AppProvider>
      <RoutedApp />
    </AppProvider>
  );
}
