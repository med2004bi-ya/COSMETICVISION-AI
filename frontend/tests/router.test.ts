import { test } from 'node:test';
import assert from 'node:assert/strict';
import { historyHref, inspectionHref, parseRoute, routeToHash } from '../src/lib/router.ts';

test('parseRoute maps known hashes', () => {
  assert.deepEqual(parseRoute(''), { name: 'dashboard' });
  assert.deepEqual(parseRoute('#/'), { name: 'dashboard' });
  assert.deepEqual(parseRoute('#/dashboard'), { name: 'dashboard' });
  assert.deepEqual(parseRoute('#/upload'), { name: 'upload' });
  assert.deepEqual(parseRoute('#/history'), { name: 'history' });
  assert.deepEqual(parseRoute('#/history?status=FAILED'), { name: 'history' });
  assert.deepEqual(parseRoute('#/settings'), { name: 'settings' });
  assert.deepEqual(parseRoute('#/Settings/'), { name: 'settings' });
});

test('parseRoute parses inspection ids', () => {
  assert.deepEqual(parseRoute('#/inspections/1'), { name: 'inspection', batchId: 1 });
  assert.deepEqual(parseRoute('#/inspections/42/'), { name: 'inspection', batchId: 42 });
  assert.deepEqual(parseRoute('#/INSPECTIONS/7'), { name: 'inspection', batchId: 7 });
});

test('parseRoute rejects invalid inspection ids and unknown paths', () => {
  assert.equal(parseRoute('#/inspections/0').name, 'notFound');
  assert.equal(parseRoute('#/inspections/abc').name, 'notFound');
  assert.equal(parseRoute('#/inspections/1/extra').name, 'notFound');
  assert.deepEqual(parseRoute('#/nope'), { name: 'notFound', path: '/nope' });
});

test('routeToHash and helpers round-trip', () => {
  assert.equal(routeToHash({ name: 'dashboard' }), '#/');
  assert.equal(routeToHash({ name: 'inspection', batchId: 12 }), '#/inspections/12');
  assert.equal(inspectionHref(12), '#/inspections/12');
  assert.equal(historyHref(), '#/history');
  assert.equal(historyHref('FAILED'), '#/history?status=FAILED');
  assert.deepEqual(parseRoute(routeToHash({ name: 'settings' })), { name: 'settings' });
  assert.deepEqual(parseRoute(routeToHash({ name: 'inspection', batchId: 5 })), {
    name: 'inspection',
    batchId: 5,
  });
});
