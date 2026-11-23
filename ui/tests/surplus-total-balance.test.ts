import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { DendryAdapter } from '../src/engine/adapter';
import { gameLib } from '../src/game-bindings';

// generalitat_surplus is the total balance: structural + .1 x output gap + .1 x the gap
// 12 months earlier - interest bill (see output-gap-cycle.test.ts for the cycle channels)
// (effective rate x debt; see debt-dynamics.test.ts). Clones share a date, so one rate.
// Each case ticks JSON clones of ONE opening that differ only in the probed input.
const G = gameLib as unknown as Record<string, (q: Record<string, any>, ...args: any[]) => void>;
const game = readFileSync(resolve(__dirname, '../../out/game.json'), 'utf8');

let openingJSON = '';
// Parse the 6 MB game once; every case starts from a JSON clone of the same opening.
function opening() {
  if (!openingJSON) {
    const adapter = DendryAdapter.fromJSONText(game);
    adapter.beginGame([1, 2, 3, 4]);
    adapter.goToScene('root.start');
    openingJSON = JSON.stringify(adapter.qualities);
  }
  return JSON.parse(openingJSON) as Record<string, any>;
}
function nextMonth(q: Record<string, any>) {
  q.month += 1;
  if (q.month > 12) { q.month = 1; q.year += 1; }
}
const clone = (q: Record<string, any>) => JSON.parse(JSON.stringify(q)) as Record<string, any>;

describe('Generalitat total balance', () => {
  it('opens with a negative output gap and closes it with growth above potential', () => {
    const q = opening();
    expect(q.output_gap).toBe(-6.5);
    const gap = q.output_gap;
    nextMonth(q);
    G.engineTick(q);
    // A 1% monthly pull toward zero plus growth above the 1.5 potential close it.
    expect(q.output_gap).toBeCloseTo(gap * .99 + (q.gdp_growth - 1.5) / 12, 12);
  });

  it('moves the balance with the output gap', () => {
    const base = opening();
    const slow = clone(base), fast = clone(base);
    fast.gdp_growth = slow.gdp_growth + 3;
    for (let i = 0; i < 6; i++) { nextMonth(slow); nextMonth(fast); G.engineTick(slow); G.engineTick(fast); }
    const gap = fast.output_gap - slow.output_gap;
    const debt = fast.public_debt - slow.public_debt;
    expect(gap).toBeGreaterThan(0);
    expect(fast.generalitat_surplus).toBeGreaterThan(slow.generalitat_surplus);
    // Apart from interest on the debt it changes, growth reaches the balance only through the
    // gap; within the first year only the own-tax channel (.1) has seen it.
    const rate = fast.interest_bill / fast.public_debt;
    expect(fast.generalitat_surplus - slow.generalitat_surplus + rate * debt).toBeCloseTo(.1 * gap, 10);
  });

  it('charges interest in the balance and not in the debt equation', () => {
    const base = opening();
    const low = clone(base), high = clone(base);
    high.public_debt = low.public_debt + 10;
    G.engineTick(low); G.engineTick(high);
    // A higher debt level adds no separate interest flow to the debt: only the
    // nominal-GDP dilution of the larger stock separates the two (2012: GDP shrinks).
    const gap = high.public_debt - low.public_debt;
    expect(Math.abs(gap - 10)).toBeLessThan(.05);
    // Opening without a bill, each stock is priced as it stands: only the debt
    // change since then reaches the balance.
    const r = low.interest_bill / low.public_debt;
    expect(high.generalitat_surplus - low.generalitat_surplus).toBeCloseTo(-r * (gap - 10), 10);

    const small = clone(base), large = clone(base);
    large.generalitat_surplus = small.generalitat_surplus - 1;
    G.engineTick(small); G.engineTick(large);
    const newDebt = large.public_debt - small.public_debt;
    expect(newDebt).toBeCloseTo(1 / 12, 10);
    // The extra borrowing costs the effective rate in the balance.
    const rate = small.interest_bill / small.public_debt;
    expect(large.generalitat_surplus - small.generalitat_surplus).toBeCloseTo(-1 - rate * newDebt, 10);
  });

  it('starts an old save without an output gap at zero, without a jump', () => {
    const base = opening();
    const old = clone(base), closed = clone(base);
    delete old.output_gap; delete old.output_gap_history;
    closed.output_gap = 0; delete closed.output_gap_history;
    G.engineTick(old); G.engineTick(closed);
    expect(Number.isFinite(old.output_gap)).toBe(true);
    expect(old.output_gap).toBeCloseTo(closed.output_gap, 12);
    expect(old.generalitat_surplus).toBeCloseTo(closed.generalitat_surplus, 12);
    expect(Math.abs(old.generalitat_surplus - base.generalitat_surplus)).toBeLessThan(.3);
  });

  it('settles a finite fiscal policy and reverses exactly the settled amount on repeal', () => {
    const base = opening();
    const control = clone(base), treated = clone(base);
    G.registerLaw(treated, {id: 'balance_probe', fiscal_ticks: 12, targets: {generalitat_surplus: .02}});
    for (let i = 0; i < 18; i++) { G.engineTick(control); G.engineTick(treated); }
    expect(treated.active_mods.balance_probe.fiscal_applied).toBeCloseTo(.24, 10);
    const interestSaved = () => control.interest_bill / control.public_debt * (control.public_debt - treated.public_debt);
    expect(treated.generalitat_surplus - control.generalitat_surplus - interestSaved()).toBeCloseTo(.24, 10);
    G.deactivateLaw(treated, 'balance_probe');
    expect(treated.generalitat_surplus - control.generalitat_surplus - interestSaved()).toBeCloseTo(0, 10);
  });
});
