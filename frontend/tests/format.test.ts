import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  classNames,
  conformityRate,
  formatBytes,
  formatDateTime,
  formatDuration,
  formatFrame,
  formatInteger,
  formatPercent,
  pluralize,
} from '../src/lib/format.ts';

test('formatBytes uses French units and sensible precision', () => {
  assert.equal(formatBytes(0), '0 o');
  assert.equal(formatBytes(-10), '0 o');
  assert.equal(formatBytes(512), '512 o');
  assert.equal(formatBytes(1536), '1,5 Ko');
  assert.equal(formatBytes(10 * 1024 * 1024), '10,0 Mo');
  assert.equal(formatBytes(250 * 1024 * 1024), '250 Mo');
});

test('formatPercent renders a French decimal with a percent sign', () => {
  assert.equal(formatPercent(0), '0,0 %');
  assert.equal(formatPercent(99.123, 1), '99,1 %');
  assert.equal(formatPercent(100, 0), '100 %');
  assert.equal(formatPercent(Number.NaN), '—');
});

test('formatDuration switches to minutes above 60 seconds', () => {
  assert.equal(formatDuration(0), '0 s');
  assert.equal(formatDuration(59), '59 s');
  assert.equal(formatDuration(60), '1 min 00 s');
  assert.equal(formatDuration(125), '2 min 05 s');
  assert.equal(formatDuration(-1), '—');
});

test('formatFrame shows frame over total only when total is known', () => {
  assert.equal(formatFrame(15, 160), '15 / 160');
  assert.equal(formatFrame(15, 0), '15');
});

test('formatInteger uses French grouping', () => {
  assert.equal(formatInteger(1234), '1\u202f234');
});

test('formatDateTime tolerates empty and invalid values', () => {
  assert.equal(formatDateTime(null), '—');
  assert.equal(formatDateTime(''), '—');
  assert.equal(formatDateTime('not-a-date'), '—');
  // Naive backend timestamps are treated as UTC and must render.
  assert.notEqual(formatDateTime('2026-12-16T20:05:49.672176'), '—');
});

test('small helpers behave as expected', () => {
  // French convention: 0 and 1 take the singular form.
  assert.equal(pluralize(0, 'flacon'), 'flacon');
  assert.equal(pluralize(1, 'flacon'), 'flacon');
  assert.equal(pluralize(2, 'flacon'), 'flacons');
  assert.equal(classNames('a', false, undefined, null, 'b'), 'a b');
  assert.equal(conformityRate(3, 4), 75);
  assert.equal(conformityRate(0, 0), null);
});
