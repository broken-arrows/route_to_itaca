import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { DendryAdapter } from '../src/engine/adapter';
import { gameLib } from '../src/game-bindings';

// Each calendar month the output gap is pulled 1% toward zero and gains (gdp_growth - 1.5)/12.
// The balance changes by .1 x the gap change (own taxes, now) + .1 x the change of the gap
// 12 calendar months earlier (financing-system revenue). Each case ticks JSON clones of ONE
// opening that differ only in the probed input.
const G = gameLib as unknown as Record<string, (q: Record<string, any>, ...args: any[]) => void>;
const game = readFileSync(resolve(__dirname, '../../out/game.json'), 'utf8');
const POTENTIAL = 1.5, PULL = .01, OWN = .1, FIN = .1;
// What is left after k monthly pulls of a scene-made gap shift of 1.
const left = (k: number) => (1 - PULL) ** k;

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
// Calendar-month key of the month `back` months before q's date.
function key(q: Record<string, any>, back = 0) {
  const i = q.year * 12 + q.month - 1 - back;
  return Math.floor(i / 12) + '-' + String(i % 12 + 1).padStart(2, '0');
}
function nextMonth(q: Record<string, any>) {
  q.month += 1;
  if (q.month > 12) { q.month = 1; q.year += 1; }
}
function monthly(q: Record<string, any>) { nextMonth(q); G.engineTick(q); }
// Balance difference net of the interest on the debt difference (both clones share a date and rate).
function netBalance(a: Record<string, any>, b: Record<string, any>) {
  const rate = a.interest_bill / a.public_debt;
  return a.generalitat_surplus - b.generalitat_surplus + rate * (a.public_debt - b.public_debt);
}

describe('Output gap cycle', () => {
  it('seeds the pre-game gap path and continues it without a first-tick jump', () => {
    const fresh = opening();
    expect(fresh.output_gap).toBe(-6.5);
    expect(Object.keys(fresh.output_gap_history)).toHaveLength(13);
    expect(fresh.output_gap_history['2011-07']).toBe(-4);
    expect(fresh.output_gap_history['2012-07']).toBe(-6.5);
    const flat = clone(fresh);
    for (const k of Object.keys(flat.output_gap_history)) flat.output_gap_history[k] = -6.5;
    const surplus0 = fresh.generalitat_surplus;
    monthly(fresh); monthly(flat);
    expect(fresh.output_gap).toBeCloseTo(-6.5 * (1 - PULL) + (fresh.gdp_growth - POTENTIAL) / 12, 12);
    // Sep 2012 reads Sep vs Aug 2011: the financing channel keeps deteriorating gently
    // (both clones share the current gap, so the pull and the own-tax channel cancel).
    expect(netBalance(fresh, flat)).toBeCloseTo(FIN * (-4.42 - -4.21), 10);
    expect(Math.abs(fresh.generalitat_surplus - surplus0)).toBeLessThan(.15);
    // 14 calendar months are kept: Aug 2011 .. Sep 2012.
    expect(Object.keys(fresh.output_gap_history).sort()).toEqual(
      ['2011-08', '2011-09', '2011-10', '2011-11', '2011-12', '2012-01', '2012-02', '2012-03',
        '2012-04', '2012-05', '2012-06', '2012-07', '2012-08', '2012-09']);
    expect(fresh.output_gap_history['2012-08']).toBe(-6.5);
  });

  it('pulls the gap 1% a month toward zero on top of growth minus potential', () => {
    const base = opening();
    monthly(base);
    const deep = clone(base), closed = clone(base);
    deep.output_gap = -8; closed.output_gap = 0;
    for (let i = 0; i < 18; i++) {
      const before = deep.output_gap;
      monthly(deep); monthly(closed);
      expect(deep.output_gap).toBeCloseTo(before * (1 - PULL) + (deep.gdp_growth - POTENTIAL) / 12, 12);
      // Same growth path: only the pull narrows the distance between the two.
      expect(deep.output_gap - closed.output_gap).toBeCloseTo(-8 * left(i + 1), 10);
    }
  });

  it('moves the balance by the own-tax elasticity times the gap change in the same month', () => {
    const base = opening();
    monthly(base);
    const slow = clone(base), fast = clone(base);
    fast.gdp_growth = slow.gdp_growth + 3;
    monthly(slow); monthly(fast);
    const gap = fast.output_gap - slow.output_gap;
    expect(gap).toBeGreaterThan(.1);
    expect(netBalance(fast, slow)).toBeCloseTo(OWN * gap, 10);
  });

  it('passes a gap change to financing-system revenue 12 calendar months later', () => {
    const base = opening();
    for (let i = 0; i < 3; i++) monthly(base);
    // A scene-made gap shift is not a monthly change of the gap, so the own-tax channel sees
    // only its pull; the shift reaches the balance when the financing channel reads the month.
    const control = clone(base), shocked = clone(base);
    shocked.output_gap += 1;
    const diffs: number[] = [];
    for (let i = 0; i < 14; i++) {
      monthly(control); monthly(shocked);
      expect(shocked.output_gap - control.output_gap).toBeCloseTo(left(i + 1), 10);
      diffs.push(netBalance(shocked, control));
    }
    for (let i = 0; i < 12; i++) expect(diffs[i]).toBeCloseTo(OWN * (left(i + 1) - 1), 10);
    // The financing channel reads the shift as it stood after the first month's pull.
    expect(diffs[12]).toBeCloseTo(OWN * (left(13) - 1) + FIN * left(1), 10);
    expect(diffs[13]).toBeCloseTo(OWN * (left(14) - 1) + FIN * left(2), 10);
  });

  it('keeps one gap step (pull included) and a 12-calendar-month lag when the tick runs weekly (Rubicon)', () => {
    const base = opening();
    for (let i = 0; i < 3; i++) monthly(base);
    const control = clone(base), shocked = clone(base);
    shocked.output_gap += 1;
    const diffs: number[] = [];
    for (let i = 0; i < 14; i++) {
      nextMonth(control); nextMonth(shocked);
      const lastMonthGap = control.output_gap;
      for (let w = 0; w < 4; w++) { G.engineTick(control); G.engineTick(shocked); }
      // Later weekly ticks replace the month's step: one pull and one step of the month's
      // last growth, however many ticks the month has.
      expect(control.output_gap).toBeCloseTo(lastMonthGap * (1 - PULL) + (control.gdp_growth - POTENTIAL) / 12, 12);
      expect(shocked.output_gap - control.output_gap).toBeCloseTo(left(i + 1), 10);
      expect(control.output_gap_history[key(control)]).toBe(control.output_gap);
      expect(Object.keys(control.output_gap_history)).toHaveLength(14);
      diffs.push(netBalance(shocked, control));
    }
    for (let i = 0; i < 12; i++) expect(Math.abs(diffs[i] - OWN * (left(i + 1) - 1))).toBeLessThan(1e-9);
    expect(diffs[12]).toBeCloseTo(OWN * (left(13) - 1) + FIN * left(1), 3);
  });

  it('continues an old save without a gap history without a jump', () => {
    const q = opening();
    for (let i = 0; i < 15; i++) monthly(q);
    const kept = clone(q), old = clone(q);
    delete old.output_gap_history;
    monthly(kept); monthly(old);
    expect(old.output_gap).toBeCloseTo(kept.output_gap, 12);
    // The old save holds its current gap for the past year, so it misses only this
    // month's financing-channel change.
    const h = kept.output_gap_history;
    const lagStep = h[key(kept, 12)] - h[key(kept, 13)];
    expect(netBalance(old, kept)).toBeCloseTo(-FIN * lagStep, 10);
    expect(Math.abs(old.generalitat_surplus - kept.generalitat_surplus)).toBeLessThan(.05);
    expect(Object.keys(old.output_gap_history)).toHaveLength(14);
    // The next month it still sees no financing change (its past year is flat).
    const keptBal = kept.generalitat_surplus, oldBal = old.generalitat_surplus;
    monthly(kept); monthly(old);
    const step = kept.output_gap_history[key(kept, 12)] - kept.output_gap_history[key(kept, 13)];
    expect((old.generalitat_surplus - oldBal) - (kept.generalitat_surplus - keptBal)).toBeCloseTo(-FIN * step, 3);
  });
});
