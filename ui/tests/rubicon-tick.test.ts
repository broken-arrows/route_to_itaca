import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DendryAdapter } from '../src/engine/adapter';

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
  Object.assign(q, { year: 2016, month: 3, week: 1, roadmap_year: 2019, ...overrides });
  // A finite fiscal law to watch the law lifecycle.
  adapter.engine.gameLib.registerLaw(q, { id: 'tick_probe', fiscal_ticks: 12, targets: { generalitat_surplus: 0.01 } });
  return { adapter, q };
}
const economy = (q: Record<string, any>) => ({
  gdp: q.gdp_growth, unemployment: q.unemployment, surplus: q.generalitat_surplus, debt: q.public_debt,
  welfare: q.welfare_index, gap: q.output_gap, spaGdp: q.spa_gdp_offset, spaUnemp: q.spa_unemp_offset,
  lawTicks: q.active_mods.tick_probe.ticks_active,
});
const politics = (q: Record<string, any>) => [q.independence_movement, q.cat_spa_relations, q.social_dissent];

describe('Rubicon weekly ticks', () => {
  it('moves the economy once per calendar month and politics every tick', () => {
    const { adapter, q } = setup({ rubicon: 1 });
    const tick = () => adapter.engine.gameLib.engineTick(q);
    tick(); // first tick of 2016-03: the month's economy
    const afterMonthly = economy(q);
    expect(afterMonthly.lawTicks).toBe(1);
    for (let week = 2; week <= 4; week++) {
      const before = politics(q);
      tick();
      expect(economy(q), `week ${week}`).toEqual(afterMonthly);
      expect(politics(q), `week ${week}`).not.toEqual(before);
    }
    q.month = 4;
    tick();
    expect(q.active_mods.tick_probe.ticks_active).toBe(2);
    expect(q.gdp_growth).not.toBe(afterMonthly.gdp);
    expect(q.public_debt).not.toBe(afterMonthly.debt);
  });

  it('keeps every tick economic outside Rubicon', () => {
    const { adapter, q } = setup({ rubicon: 0 });
    for (let i = 0; i < 3; i++) adapter.engine.gameLib.engineTick(q);
    expect(q.active_mods.tick_probe.ticks_active).toBe(3);
  });

  it('runs the economy once across four weekly turns of the real loop', () => {
    const { adapter, q } = setup({ rubicon: 1, month_actions: 0, month_actions_last: 0 });
    adapter.engine.gameLib.engineTick(q); // March's monthly tick already happened
    const startTicks = q.active_mods.tick_probe.ticks_active;
    const weeks: number[] = [];
    const moved: boolean[] = [];
    for (let i = 0; i < 4; i++) {
      const before = politics(q);
      q.month_actions = (q.month_actions_last || 0) + 1;
      adapter.goToScene('post_event');
      weeks.push(q.year * 12 + q.month);
      moved.push(JSON.stringify(politics(q)) !== JSON.stringify(before));
    }
    // Weeks 2-4 of March, then the first week of April.
    expect(weeks).toEqual([2016 * 12 + 3, 2016 * 12 + 3, 2016 * 12 + 3, 2016 * 12 + 4]);
    expect(moved).toEqual([true, true, true, true]);
    expect(q.active_mods.tick_probe.ticks_active).toBe(startTicks + 1);
  });
});
