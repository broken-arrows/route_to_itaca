import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DendryAdapter } from '../src/engine/adapter';

// Voters judge the Generalitat on welfare and unemployment LEVELS: each
// cabinet's economic record starts at 0 and settles toward a level target, and
// Parlament votes move with the record's change. Pairs share one random stream.

const gameText = readFileSync(resolve(import.meta.dirname, '../../out/game.json'), 'utf8');
const errors = vi.spyOn(console, 'error').mockImplementation(() => {});
vi.spyOn(console, 'info').mockImplementation(() => {});
vi.spyOn(console, 'warn').mockImplementation(() => {});
afterEach(() => {
  const actionErrors = errors.mock.calls.filter(([message]) => String(message).includes('Scene action error'));
  errors.mockClear();
  expect(actionErrors).toEqual([]);
});

function setup(overrides: Record<string, any> = {}) {
  const adapter = DendryAdapter.fromJSONText(gameText);
  adapter.beginGame([1, 2, 3, 4]);
  adapter.goToScene('root.start');
  const q = adapter.qualities as Record<string, any>;
  Object.assign(q, {
    year: 2014, month: 3, week: 1, roadmap_year: 2019, rubicon: 0, active_mods: {}, game_random_state: 123,
    cat_coalition: ['ciu'], cat_coalition_support: [], cat_coalition_abstain: [], unemployment: 15,
    ...overrides,
  });
  return { q, lib: adapter.engine.gameLib };
}
const target = (q: Record<string, any>) => (q.welfare_index - 65) - 0.4 * (q.unemployment - 15);
const supportOf = (q: Record<string, any>, party: string) =>
  q.parlament_constituencies.flatMap((c: string) => q.parlament_demographics.map((d: string) => Number(q[`${party}_parlament_${c}_${d}_support`]) || 0))
    .reduce((n: number, x: number) => n + x, 0);

describe('Parlament economic record', () => {
  it("settles a cabinet's record toward the welfare/unemployment level target", () => {
    const { q, lib } = setup({ welfare_index: 50, parlament_economic_record: { cabinet: 'icr', value: 0 } });
    lib.engineTick(q);
    expect(q.parlament_economic_record.cabinet).toBe('icr');
    expect(q.parlament_economic_record.value).toBeCloseTo(0.04 * target(q), 8);
  });

  it('starts a new cabinet from zero, keyed on families (a CiU→CDC rename keeps it)', () => {
    const renamed = setup({ welfare_index: 50, cat_coalition: ['cdc'], parlament_economic_record: { cabinet: 'icr', value: -8 } });
    renamed.lib.engineTick(renamed.q);
    expect(renamed.q.parlament_economic_record.value).toBeCloseTo(-8 + 0.04 * (target(renamed.q) + 8), 8);

    const fresh = setup({ welfare_index: 50, cat_coalition: ['psc'], parlament_economic_record: { cabinet: 'icr', value: -8 } });
    fresh.lib.engineTick(fresh.q);
    expect(fresh.q.parlament_economic_record.cabinet).toBe('psc');
    expect(fresh.q.parlament_economic_record.value).toBeCloseTo(0.04 * target(fresh.q), 8);
  });

  it('keeps charging a cabinet that holds welfare low, though welfare is rising', () => {
    // A rebuilds from 45 (monthly deltas favour A); B sits near its target at 75.
    const a = setup({ welfare_index: 45 });
    const b = setup({ welfare_index: 75 });
    const before = supportOf(a.q, 'ciu');
    expect(supportOf(b.q, 'ciu')).toBeCloseTo(before, 8);
    for (let i = 0; i < 12; i++) {
      for (const g of [a, b]) {
        g.lib.engineTick(g.q);
        g.q.month = g.q.month === 12 ? 1 : g.q.month + 1;
        if (g.q.month === 1) g.q.year += 1;
      }
    }
    expect(a.q.welfare_index).toBeLessThan(b.q.welfare_index);
    expect(supportOf(b.q, 'ciu') - supportOf(a.q, 'ciu')).toBeGreaterThan(0.5);
  });
});
