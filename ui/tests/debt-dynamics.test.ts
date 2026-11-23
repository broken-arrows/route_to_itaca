import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { DendryAdapter } from '../src/engine/adapter';
import { gameLib } from '../src/game-bindings';

// Debt is a ratio to nominal GDP and interest is a bill on the whole stock:
//   debt' = debt - total/12 - debt * n/(1+n)/12,  n = gdp_growth + deflator
//   total -= r_eff * debt' - previous bill
// Each case ticks JSON clones of ONE opening that differ only in the probed input.
// Past the yearly tables (2030) the deflator is 1.5 and the effective rate 1.0, so
// the identities can be checked exactly; inside them r is read back as bill / debt.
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
const clone = (q: Record<string, any>) => JSON.parse(JSON.stringify(q)) as Record<string, any>;
const rate = (q: Record<string, any>) => q.interest_bill / q.public_debt;
function late(debt = 30) {
  const q = opening();
  Object.assign(q, { year: 2030, month: 6, public_debt: debt, difficulty: 0, gdp_growth: 2, output_gap: 0 });
  q.interest_bill = .01 * debt;
  return q;
}

describe('Generalitat debt dynamics', () => {
  it('shrinks the ratio with nominal growth (denominator effect)', () => {
    const q = late(30);
    const debt = q.public_debt, bill = q.interest_bill;
    G.engineTick(q);
    // Balance before the bill update = final balance + the bill change it paid.
    const balance = q.generalitat_surplus + (q.interest_bill - bill);
    const n = (q.gdp_growth + 1.5) / 100;
    expect(q.public_debt).toBeCloseTo(debt - balance / 12 - debt * n / (1 + n) / 12, 10);

    // With a zero balance every month the ratio falls by about debt * n/(1+n) a year.
    const y = late(30);
    y.active_mods = {}; // no law effects (the opening's fiscal laws still have unpaid remainders that would settle here)
    let expected = 0;
    for (let i = 0; i < 12; i++) {
      y.generalitat_surplus = 0;
      // Advance the calendar: the cycle moves once per calendar month.
      y.month += 1;
      if (y.month > 12) { y.month = 1; y.year += 1; }
      const before = y.public_debt;
      G.engineTick(y);
      const g = (y.gdp_growth + 1.5) / 100;
      expected += before * g / (1 + g) / 12;
    }
    // Sanity bound only: growth is random (Math.random-seeded opening), ~.75 on average.
    expect(expected).toBeGreaterThan(.3);
    // Only the within-month noise and cycle (|.| < ~.1 a month, /12) separate the two.
    expect(30 - y.public_debt).toBeCloseTo(expected, 1);
  });

  it('charges the bill change to the balance when the deficit adds debt', () => {
    const base = late(30);
    const small = clone(base), large = clone(base);
    large.generalitat_surplus = small.generalitat_surplus - 1;
    G.engineTick(small); G.engineTick(large);
    const newDebt = large.public_debt - small.public_debt;
    expect(newDebt).toBeCloseTo(1 / 12, 10);
    expect(rate(small)).toBeCloseTo(.01, 12);
    expect(large.interest_bill - small.interest_bill).toBeCloseTo(.01 * newDebt, 12);
    expect(large.generalitat_surplus - small.generalitat_surplus).toBeCloseTo(-1 - .01 * newDebt, 10);
  });

  it('charges interest on a scene-made debt increase on the next tick', () => {
    const q = opening();
    G.engineTick(q);
    const control = clone(q), borrowed = clone(q);
    borrowed.public_debt += 1; // generalitat_economy_card @borrow
    G.engineTick(control); G.engineTick(borrowed);
    const r = rate(control);
    expect(r).toBeGreaterThan(.02); // 2012-13: pre-FLA-refinancing rates
    const extraDebt = borrowed.public_debt - control.public_debt;
    // 2012 nominal GDP shrinks, so the larger stock also grows slightly faster.
    expect(Math.abs(extraDebt - 1)).toBeLessThan(.01);
    expect(borrowed.generalitat_surplus - control.generalitat_surplus).toBeCloseTo(-r * extraDebt, 10);
    // From then on the higher bill stays in the balance; only its changes are charged.
    G.engineTick(control); G.engineTick(borrowed);
    const second = (borrowed.generalitat_surplus - control.generalitat_surplus) + rate(control) * (borrowed.public_debt - control.public_debt);
    expect(second).toBeCloseTo(0, 10);
  });

  it('moves the balance by -dr x debt when the rate changes with the debt unchanged', () => {
    const base = late(30);
    const steady = clone(base), refinanced = clone(base);
    refinanced.interest_bill = (.01 + .015) * 30; // last month's rate was 1.5 points higher
    G.engineTick(steady); G.engineTick(refinanced);
    expect(refinanced.public_debt).toBeCloseTo(steady.public_debt, 12);
    expect(refinanced.interest_bill).toBeCloseTo(steady.interest_bill, 12);
    expect(refinanced.generalitat_surplus - steady.generalitat_surplus).toBeCloseTo(.015 * 30, 10);
  });

  it('lowers the effective rate with the FLA refinancing without a January step', () => {
    const q = opening();
    const rates: Record<string, number> = {};
    while (q.year < 2017) {
      q.month += 1;
      if (q.month > 12) { q.month = 1; q.year += 1; }
      G.engineTick(q);
      rates[q.year + '-' + q.month] = rate(q);
    }
    expect(rates['2016-7']).toBeLessThan(rates['2014-7'] / 2);
    const series = Object.values(rates);
    const steps = series.slice(1).map((r, i) => Math.abs(r - series[i]));
    // Interpolated: no month moves by more than a twelfth of the largest yearly change (+ slack).
    expect(Math.max(...steps)).toBeLessThan(.0012);
  });

  it('opens a new game and an old save without interest_bill without a jump', () => {
    const fresh = opening();
    expect(fresh.interest_bill).toBeUndefined();
    const debt0 = fresh.public_debt;
    const priced = clone(fresh);
    G.engineTick(fresh);
    const r = rate(fresh);
    // The first tick prices the opening stock at the current rate: only this month's new debt is charged.
    priced.interest_bill = r * debt0;
    G.engineTick(priced);
    expect(priced.generalitat_surplus).toBeCloseTo(fresh.generalitat_surplus, 12);
    expect(Math.abs(fresh.interest_bill - r * debt0)).toBeLessThan(.01);

    const saved = clone(fresh);
    for (let i = 0; i < 4; i++) { saved.month += 1; G.engineTick(saved); }
    const withBill = clone(saved), old = clone(saved);
    delete old.interest_bill;
    withBill.month += 1; old.month += 1;
    const bill0 = withBill.interest_bill, d0 = withBill.public_debt;
    G.engineTick(withBill); G.engineTick(old);
    expect(old.interest_bill).toBeCloseTo(withBill.interest_bill, 12);
    // The old save misses only this month's rate change on its stock.
    expect(old.generalitat_surplus - withBill.generalitat_surplus).toBeCloseTo(rate(old) * d0 - bill0, 12);
    expect(Math.abs(old.generalitat_surplus - withBill.generalitat_surplus)).toBeLessThan(.02);
  });
});
