import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { DendryAdapter } from '../src/engine/adapter';

const gameText = readFileSync(resolve(import.meta.dirname, '../../out/game.json'), 'utf8');

// A started game whose post_event only advances the calendar: historical
// newspaper items and elections are isolated so they cannot hold the clock.
function setup(seed: number, overrides: Record<string, unknown> = {}) {
  const adapter = DendryAdapter.fromJSONText(gameText);
  adapter.beginGame([1, 2, 3, 4]);
  adapter.goToScene('root.start');
  const game = (adapter.engine as any).game;
  game.tagLookup.event = {};
  game.tagLookup.election = {};
  Object.assign(adapter.qualities, {
    year: 2014, month: 3, week: 1, time: 19, month_actions: 0, month_actions_last: 0, rubicon: false,
    spanish_pm_party: 'pp', spanish_coalition: ['pp'],
    game_random_seed: seed, game_random_state: seed, ...overrides,
  });
  return adapter;
}

// Each month starts both tracks at zero, so the post-tick value is exactly
// that month's scandal (decay of zero is zero).
function simulateMonths(adapter: DendryAdapter, months: number) {
  const q = adapter.qualities;
  const sizes: Record<'pp' | 'psoe', number[]> = { pp: [], psoe: [] };
  for (let i = 0; i < months; i++) {
    Object.assign(q, { year: 2014, month: 3, time: 19, corruption_pp: 0, corruption_psoe: 0, month_actions: 1 });
    adapter.goToScene('post_event');
    expect(q.month).toBe(4);
    for (const party of ['pp', 'psoe'] as const) {
      const value = q['corruption_' + party];
      expect(Number.isFinite(value), `${party} month ${i}`).toBe(true);
      if (value > 0) sizes[party].push(value);
    }
  }
  return sizes;
}

describe('monthly corruption scandals', () => {
  it('hits the governing party at the agreed rate and the opposition at a third', () => {
    const months = 400;
    const totals = { pp: [] as number[], psoe: [] as number[] };
    for (const seed of [11, 12, 13]) {
      const sizes = simulateMonths(setup(seed), months);
      totals.pp.push(...sizes.pp);
      totals.psoe.push(...sizes.psoe);
    }
    const n = months * 3;
    // Governing PP 4%/month (expected 48 of 1200); opposition PSOE 1%/month (12).
    expect(totals.pp.length).toBeGreaterThan(n * 0.04 * 0.6);
    expect(totals.pp.length).toBeLessThan(n * 0.04 * 1.5);
    expect(totals.psoe.length).toBeGreaterThan(0);
    expect(totals.psoe.length).toBeLessThan(n * 0.01 * 2.2);
    expect(totals.pp.length).toBeGreaterThan(totals.psoe.length * 2);
    for (const size of [...totals.pp, ...totals.psoe]) {
      expect(size).toBeGreaterThanOrEqual(3);
      expect(size).toBeLessThan(6);
    }
  }, 300_000);

  it('rates a PSOE Gobierno at 3% and leaves PP at a third', () => {
    const months = 400;
    const totals = { pp: 0, psoe: 0 };
    for (const seed of [21, 22, 23]) {
      const sizes = simulateMonths(setup(seed, { spanish_pm_party: 'psoe', spanish_coalition: ['psoe'] }), months);
      totals.pp += sizes.pp.length;
      totals.psoe += sizes.psoe.length;
    }
    const n = months * 3;
    // PSOE 3% (expected 36 of 1200); PP 4%/3 (expected 16).
    expect(totals.psoe).toBeGreaterThan(n * 0.03 * 0.6);
    expect(totals.psoe).toBeLessThan(n * 0.03 * 1.5);
    expect(totals.pp).toBeGreaterThan(n * 0.04 / 3 * 0.4);
    expect(totals.pp).toBeLessThan(n * 0.04 / 3 * 1.8);
  }, 300_000);

  it('accumulates more on a governing PP than on an opposition PSOE over 300 months, without NaN or overflow', () => {
    const a = setup(31, { corruption_pp: 0, corruption_psoe: 0 });
    const q = a.qualities;
    let ppMonths = 0;
    for (let i = 0; i < 300; i++) {
      Object.assign(q, { year: 2014, month: 3, time: 19, month_actions: 1 });
      const before = q.corruption_pp;
      a.goToScene('post_event');
      if (q.corruption_pp > before) ppMonths++;
      expect(Number.isFinite(q.corruption_pp)).toBe(true);
      expect(Number.isFinite(q.corruption_psoe)).toBe(true);
      expect(q.corruption_pp).toBeLessThanOrEqual(100);
      expect(q.corruption_psoe).toBeGreaterThanOrEqual(0);
    }
    expect(ppMonths).toBeGreaterThan(0);
    expect(q.corruption_pp).toBeGreaterThan(q.corruption_psoe);
  }, 300_000);

  it('does not roll on post_event visits that do not advance the month', () => {
    const a = setup(41);
    const q = a.qualities;
    for (let i = 0; i < 300; i++) {
      Object.assign(q, { corruption_pp: 0, corruption_psoe: 0, month_actions: 0 });
      a.goToScene('post_event');
      expect(q.month).toBe(3);
      expect(q.corruption_pp).toBe(0);
      expect(q.corruption_psoe).toBe(0);
    }
  }, 300_000);

  it('rolls once per calendar month in weekly Rubicon time, never on the other weeks', () => {
    const a = setup(51, { rubicon: true, week: 1, month_actions: 0, month_actions_last: 0 });
    const q = a.qualities;
    let monthChanges = 0;
    let fires = 0;
    for (let i = 0; i < 1200; i++) {
      // One action spent and reset: post_event advances one week.
      Object.assign(q, { year: 2014, time: 19, corruption_pp: 0, corruption_psoe: 0, month_actions: 0, month_actions_last: 1 });
      if (q.month > 11) q.month = 3;
      const month = q.month;
      a.goToScene('post_event');
      const changed = q.month !== month;
      if (changed) monthChanges++;
      const fired = q.corruption_pp > 0 || q.corruption_psoe > 0;
      if (fired) fires++;
      if (!changed) expect(fired, `week ${i}`).toBe(false);
    }
    expect(monthChanges).toBe(300);
    expect(fires).toBeGreaterThan(0);
  }, 300_000);
});
