// Minimal hash-based router helpers (no external dependency).
// Kept free of React imports so it can be unit-tested with `node --test`.

export type Route =
  | { name: 'dashboard' }
  | { name: 'upload' }
  | { name: 'inspection'; batchId: number }
  | { name: 'history' }
  | { name: 'settings' }
  | { name: 'notFound'; path: string };

export function parseRoute(hash: string): Route {
  const raw = hash.replace(/^#/, '');
  const withoutQuery = raw.split('?')[0] ?? '';
  const path = `/${withoutQuery.replace(/^\/+/, '').replace(/\/+$/, '')}`.toLowerCase();

  if (path === '/' || path === '/dashboard') return { name: 'dashboard' };
  if (path === '/upload') return { name: 'upload' };
  if (path === '/history') return { name: 'history' };
  if (path === '/settings') return { name: 'settings' };

  const match = /^\/inspections\/(\d+)$/.exec(path);
  if (match) {
    const batchId = Number(match[1]);
    if (Number.isSafeInteger(batchId) && batchId > 0) {
      return { name: 'inspection', batchId };
    }
  }

  return { name: 'notFound', path: path || '/' };
}

export function routeToHash(route: Route): string {
  switch (route.name) {
    case 'dashboard':
      return '#/';
    case 'upload':
      return '#/upload';
    case 'inspection':
      return `#/inspections/${route.batchId}`;
    case 'history':
      return '#/history';
    case 'settings':
      return '#/settings';
    case 'notFound':
      return `#${route.path}`;
  }
}

export function inspectionHref(batchId: number): string {
  return `#/inspections/${batchId}`;
}

export function historyHref(status?: string): string {
  if (!status) return '#/history';
  return `#/history?status=${encodeURIComponent(status)}`;
}
