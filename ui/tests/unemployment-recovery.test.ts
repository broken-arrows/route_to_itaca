import { it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { DendryAdapter } from '../src/engine/adapter';
import { gameLib } from '../src/game-bindings';

const lib = gameLib as any;
const game = readFileSync('../out/game.json', 'utf8');
function fixture(unemployment: number, growth = 3) {
  const adapter = DendryAdapter.fromJSONText(game);
  adapter.beginGame([1, 2, 3, 4]);
  adapter.goToScene('root.start');
  const q = adapter.qualities as Record<string, any>;
  Object.assign(q, { unemployment, gdp_growth: growth, active_mods: {}, game_random_state: 123 });
  return q;
}

it('absorbs unemployment faster at high slack but continues below 10%', () => {
  const rates = [10, 14, 20, 25, 30];
  const states = rates.map(rate => fixture(rate));
  states.forEach(q => lib.engineTick(q));
  states.forEach(q => expect(q.gdp_growth).toBeCloseTo(states[0].gdp_growth, 10));
  const gains = states.map((q, i) => rates[i] - q.unemployment);
  expect(gains[0]).toBeGreaterThan(0);
  expect(gains[1]).toBeGreaterThan(gains[0]);
  expect(gains[2]).toBeGreaterThan(gains[1]);
  expect(gains[3]).toBeGreaterThan(gains[2]);
  expect(gains[4]).toBeCloseTo(gains[3], 10);
});

// Recessions cost jobs at full strength up to 15% unemployment, fading to a
// fifth of it (the old 0.3) at 25%: the jobs left in a deep slump are the core.
it.each([[10, 1.5], [15, 1.5], [20, 0.75], [25, 0.3], [30, 0.3]])(
  'loses jobs in a recession at %s percent unemployment with slope %s', (rate, slope) => {
    const q = fixture(rate, -3);
    lib.engineTick(q);
    expect(q.gdp_growth).toBeLessThan(0);
    expect(q.unemployment - rate).toBeCloseTo(-q.gdp_growth / 12 * slope, 10);
  },
);

it('uses the Spanish rate for the Spanish recession slope', () => {
  const q = fixture(10, -3);
  q.spa_unemp_offset = 15;
  lib.engineTick(q);
  expect(q.gdp_growth + q.spa_gdp_offset).toBeLessThan(0);
  expect(q.unemployment + q.spa_unemp_offset - 25).toBeCloseTo(-(q.gdp_growth + q.spa_gdp_offset) / 12 * 0.3, 10);
});

// unemployment_recovery is a level in points, held while the law is active.
// Multi-tick pairs start at 30%: both the growth and the recession slopes are
// flat there, so the law's own difference cannot feed back into them.
const LAW = { id: 'employment_test', targets: { unemployment_recovery: .08 } };
const pair = (rate = 30, growth = 3) => [fixture(rate, growth), fixture(rate, growth)] as const;
const tickBoth = (a: any, b: any, n = 1) => { for (let i = 0; i < n; i++) { lib.engineTick(a); lib.engineTick(b); } };

it('holds a level: full effect in the first month and no more after', () => {
  const [control, treated] = pair();
  lib.registerLaw(treated, LAW);
  tickBoth(control, treated);
  expect(control.unemployment - treated.unemployment).toBeCloseTo(.08, 10);
  expect(treated.game_random_state).toBe(control.game_random_state);
  tickBoth(control, treated);
  expect(control.unemployment - treated.unemployment).toBeCloseTo(.08, 10);
});

it('ramps a level in over ramp_ticks', () => {
  const [control, treated] = pair();
  lib.registerLaw(treated, { id: 'employment_test', ramp_ticks: 4, targets: { unemployment_recovery: .4 } });
  tickBoth(control, treated, 2);
  expect(control.unemployment - treated.unemployment).toBeCloseTo(.2, 10);
  tickBoth(control, treated, 4);
  expect(control.unemployment - treated.unemployment).toBeCloseTo(.4, 10);
});

it('gives the whole level back on repeal', () => {
  const [control, treated] = pair();
  lib.registerLaw(treated, LAW);
  tickBoth(control, treated, 3);
  lib.deactivateLaw(treated, LAW.id);
  tickBoth(control, treated);
  expect(control.unemployment - treated.unemployment).toBeCloseTo(0, 10);
  tickBoth(control, treated);
  expect(control.unemployment - treated.unemployment).toBeCloseTo(0, 10);
});

it('counts a re-enacted law once', () => {
  const [control, treated] = pair();
  lib.registerLaw(treated, LAW);
  tickBoth(control, treated);
  lib.registerLaw(treated, LAW);
  tickBoth(control, treated);
  expect(control.unemployment - treated.unemployment).toBeCloseTo(.08, 10);
  lib.registerLaw(treated, { id: LAW.id, targets: { unemployment_recovery: .2 } });
  tickBoth(control, treated);
  expect(control.unemployment - treated.unemployment).toBeCloseTo(.2, 10);
});

it.each([1, 5, 9])('applies the full level at %s percent unemployment', rate => {
  // A recession keeps the 0 bound from clipping the effect.
  const [control, treated] = pair(rate, -3);
  lib.registerLaw(treated, LAW);
  tickBoth(control, treated);
  expect(control.unemployment - treated.unemployment).toBeCloseTo(.08, 10);
});

it('does not jump on an entry saved by the old monthly-flow code', () => {
  const [control, treated] = pair();
  treated.active_mods.old_law = {
    def: { id: 'old_law', targets: { unemployment_recovery: .02 } },
    active: true, hidden: false, ticks_active: 30, live_effect: { unemployment_recovery: .02 },
  };
  tickBoth(control, treated);
  expect(control.unemployment - treated.unemployment).toBeCloseTo(0, 10);
});

it('keeps 20% of the level in the Spanish series', () => {
  const [control, treated] = pair();
  lib.registerLaw(treated, LAW);
  tickBoth(control, treated, 3);
  const spain = (q: any) => q.unemployment + q.spa_unemp_offset;
  expect(spain(treated) - spain(control)).toBeCloseTo(-.016, 10);
});

it('applies the level once in a Rubicon month', () => {
  const [control, treated] = pair();
  for (const q of [control, treated]) Object.assign(q, { rubicon: 1, year: 2016, month: 3, week: 1 });
  lib.registerLaw(treated, LAW);
  for (let week = 1; week <= 4; week++) {
    control.week = treated.week = week;
    tickBoth(control, treated);
  }
  expect(control.unemployment - treated.unemployment).toBeCloseTo(.08, 10);
});

it('preserves policy job losses below 10% unemployment', () => {
  const control = fixture(5), treated = fixture(5);
  lib.registerLaw(treated, { id: 'job_losses', targets: { unemployment_recovery: -.08 } });
  lib.engineTick(control); lib.engineTick(treated);
  expect(treated.unemployment - control.unemployment).toBeCloseTo(.08, 10);
});

it('continues growth-driven recovery below 10% at one fifth of reference strength', () => {
  const low = fixture(5), reference = fixture(20);
  lib.engineTick(low); lib.engineTick(reference);
  expect(5 - low.unemployment).toBeGreaterThan(0);
  expect(5 - low.unemployment).toBeCloseTo((20 - reference.unemployment) * .2, 10);
});

it('allows full employment but never negative unemployment', () => {
  const q = fixture(.01);
  lib.registerLaw(q, { id: 'employment_test', targets: { unemployment_recovery: 1 } });
  lib.engineTick(q);
  expect(q.unemployment).toBe(0);
  lib.engineTick(q);
  expect(q.unemployment).toBe(0);
});
