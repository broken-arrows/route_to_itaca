import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DendryAdapter } from '../src/engine/adapter';

// Welfare moves toward a moving target: base + colour level + law levels −
// unemployment above a reference. Cuts bite at 4% of the gap a month,
// rebuilding at 2%. Pairs share one random stream, so the noise cancels.

const gameText = readFileSync(resolve(import.meta.dirname, '../../out/game.json'), 'utf8');
const errors = vi.spyOn(console, 'error').mockImplementation(() => {});
vi.spyOn(console, 'info').mockImplementation(() => {});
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
  Object.assign(q, { year: 2016, month: 3, week: 1, roadmap_year: 2019, rubicon: 0, unemployment: 10, active_mods: {}, game_random_state: 123, ...overrides });
  return { q, lib: adapter.engine.gameLib };
}
const pair = (a: Record<string, any>, b: Record<string, any>) => [setup(a), setup(b)] as const;
const tickBoth = (a: any, b: any, n = 1) => {
  for (let i = 0; i < n; i++) { a.lib.engineTick(a.q); b.lib.engineTick(b.q); }
};
const shiftColour = (q: Record<string, any>, by: number) => {
  for (const key of Object.keys(q.WELFARE_LEVEL_BY_GEN)) q.WELFARE_LEVEL_BY_GEN[key] += by;
};

describe('welfare target', () => {
  it('cuts at 4% of the gap', () => {
    const [a, b] = pair({ welfare_index: 85 }, { welfare_index: 95 });
    tickBoth(a, b);
    expect(b.q.welfare_index - a.q.welfare_index).toBeCloseTo(10 * 0.96, 8);
  });

  it('rebuilds at 2% of the gap', () => {
    const [a, b] = pair({ welfare_index: 30 }, { welfare_index: 40 });
    tickBoth(a, b);
    expect(b.q.welfare_index - a.q.welfare_index).toBeCloseTo(10 * 0.98, 8);
  });

  it('colour moves the target by its level', () => {
    const [a, b] = pair({ welfare_index: 30 }, { welfare_index: 30 });
    shiftColour(b.q, 2);
    tickBoth(a, b);
    expect(b.q.welfare_index - a.q.welfare_index).toBeCloseTo(0.02 * 2, 8);
  });

  it('a law shifts the target as a level, never a growing push', () => {
    const [a, b] = pair({ welfare_index: 30 }, { welfare_index: 30 });
    b.lib.registerLaw(b.q, { id: 'welfare_probe', targets: { welfare_index_growth: 5 } });
    tickBoth(a, b);
    expect(b.q.welfare_index - a.q.welfare_index).toBeCloseTo(0.1, 8);
    tickBoth(a, b, 83);
    const held = b.q.welfare_index - a.q.welfare_index;
    expect(held).toBeGreaterThan(3);
    // near the target the shared noise can put A and B on opposite sides of
    // their own targets (cut vs rebuild rate), so allow a little over 5.
    expect(held).toBeLessThan(6); // the old monthly flow gave 420 here
  });

  it('unemployment above the reference lowers the target', () => {
    const [a, b] = pair({ welfare_index: 30, unemployment: 10 }, { welfare_index: 30, unemployment: 20 });
    tickBoth(a, b);
    const expected = -0.02 * 0.8 * (b.q.unemployment - Math.max(10, a.q.unemployment));
    expect(b.q.welfare_index - a.q.welfare_index).toBeCloseTo(expected, 8);
  });

  it("half of Madrid's welfare level reaches the Catalan target", () => {
    // PSOE_min +1.5 vs Podemos +3; unemployment stays well below the reference,
    // so the unemployment term is 0 in both games.
    const [a, b] = pair({ welfare_index: 30, unemployment: 5, spanish_coalition: ['psoe'] }, { welfare_index: 30, unemployment: 5, spanish_coalition: ['podemos'] });
    tickBoth(a, b);
    expect(Math.max(a.q.unemployment, b.q.unemployment)).toBeLessThan(10);
    expect(b.q.welfare_index - a.q.welfare_index).toBeCloseTo(0.02 * 0.5 * (3 - 1.5), 8);
  });

  it('a shock fades at the cut rate', () => {
    const [a, b] = pair({ welfare_index: 90 }, { welfare_index: 95 });
    tickBoth(a, b, 12);
    expect(b.q.welfare_index - a.q.welfare_index).toBeCloseTo(5 * 0.96 ** 12, 6);
  });

  it('reads a missing colour table as 0', () => {
    const { q, lib } = setup({ welfare_index: 60 });
    delete q.WELFARE_LEVEL_BY_GEN;
    lib.engineTick(q);
    expect(Number.isFinite(q.welfare_index)).toBe(true);
  });
});
