import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { DendryAdapter } from '../src/engine/adapter';

// PSOE's recovery: the monthly 4f win-back of Podemos voters is softer under
// Madina, Díaz or the post-coup interim council and while the PSOE governs; Cs
// and the PSOE trade centre voters both ways; part of PP's corruption bleed
// goes to the PSOE once corruption is high; the January 2019 mobilization
// against Vox fills the PSOE's gap instead of stacking on top of a recovered
// PSOE, and is smaller while the PSOE leads the Gobierno.

const source = readFileSync('../source/lib/cat_engine.js', 'utf8');
const game = readFileSync('../out/game.json', 'utf8');
// Direct calls skip monthPasses step 7b, so the Spanish offsets did not move.
const UNCHANGED_OFFSETS = { gdp: 0, unemp: 0, welfare: 0, dissent: 0 };

// Deltas one Congreso step adds in one constituency, between two markers.
function probe(region: string, start: string, end: string, support: Record<string, number>, overrides: Record<string, unknown>) {
  let before: any, after: any;
  let code = source.replace('engineTick: monthPasses,', 'engineTick: monthPasses, testCongreso: monthPassesCongreso,');
  for (const [marker, phase] of [[start, 0], [end, 1]] as const) {
    expect(code.split(marker)).toHaveLength(2);
    code = code.replace(marker, `      capture(${phase}, deltas);\n${marker}`);
  }
  const module = { exports: {} as any };
  new Function('module', 'capture', code)(module, (phase: number, deltas: any) => {
    if (phase) after = { ...deltas }; else before = { ...deltas };
  });
  const q: any = { congreso_constituencies: [region], ['congreso_parties_' + region]: Object.keys(support).filter(p => p !== 'abstain'),
    gdp_growth: 0, unemployment: 20, welfare_index: 50, social_dissent: 50, cat_spa_relations: 50, game_random_state: 123,
    podemos_channeling: 0.3, corruption_pp: 0, spanish_coalition: ['pp'], spanish_pm_party: 'pp', psoe_leader: 'Pedro Sánchez', ...overrides };
  for (const [p, v] of Object.entries(support)) q[p + '_congreso_' + region + '_support'] = v;
  module.exports.testCongreso(q, UNCHANGED_OFFSETS);
  return Object.fromEntries(Object.keys(after).map(p => [p, after[p] - before[p]]));
}

// A large Podemos and low channeling: step 4f returns voters to the PSOE.
const winBack = (overrides: Record<string, unknown>) => probe('rest', '      // 4f. Podemos channeling', '      // Regional competition is two-way:',
  { pp: 25, psoe: 20, podemos: 25, abstain: 30 }, overrides).psoe;
const centre = (support: Record<string, number>, overrides: Record<string, unknown> = {}, region = 'rest') =>
  probe(region, '      // Centre competition:', '      // Catalan competition and accountability', support, overrides);
const corruption = (support: Record<string, number>, overrides: Record<string, unknown>) =>
  probe('rest', '      // 4b. PP corruption', '      // 4c. PSOE corruption', support, overrides);

function january(rest: Record<string, number>, overrides: Record<string, unknown> = {}) {
  const compiled = JSON.parse(game);
  compiled.scenes['post_event.events_choice'].options = [];
  compiled.scenes['post_event.elections_choice'].options = [];
  const adapter = DendryAdapter.fromJSONText(JSON.stringify(compiled));
  adapter.beginGame([1, 2, 3, 4]);
  adapter.goToScene('root.start');
  const q = adapter.qualities as any;
  Object.assign(q, { player_party: 'erc', year: 2019, month: 1, month_actions: 0, month_actions_last: 0, rubicon: false,
    cat_spa_relations: 5, spanish_pm_party: 'pp', upn_in_pp: false, vox_active: true, hidden_vox_surge: false,
    psoe_leadership_mult: 1, ...overrides });
  for (const p of q.congreso_parties_rest) q[`${p}_congreso_rest_support`] = 0;
  for (const [p, v] of Object.entries(rest)) q[`${p}_congreso_rest_support`] = v;
  const before = { rest: q.psoe_congreso_rest_support, euskadi: q.psoe_congreso_euskadi_support };
  adapter.goToScene('post_event');
  expect(q.hidden_vox_surge).toBe(true);
  return { rest: q.psoe_congreso_rest_support - before.rest, euskadi: q.psoe_congreso_euskadi_support - before.euskadi };
}

describe('PSOE recovery', () => {
  it('wins back fewer Podemos voters under a soft or caretaker leadership', () => {
    const sanchez = winBack({});
    expect(sanchez).toBeGreaterThan(0);
    for (const leader of ['Eduardo Madina', 'Susana Díaz', '???']) {
      const soft = winBack({ psoe_leader: leader });
      expect(soft, leader).toBeGreaterThan(0);
      expect(soft, leader).toBeLessThan(0.95 * sanchez);
    }
    expect(winBack({ psoe_leader: 'Alfredo Pérez Rubalcaba' })).toBeCloseTo(sanchez, 12);
    // The post-coup interim council wins back fewer than a soft leader.
    expect(winBack({ psoe_leader: '???' })).toBeLessThan(0.9 * winBack({ psoe_leader: 'Susana Díaz' }));
  });

  it('wins back fewer Podemos voters while it leads the Gobierno', () => {
    const opposition = winBack({});
    const governing = winBack({ spanish_coalition: ['psoe'], spanish_pm_party: 'psoe' });
    expect(governing).toBeGreaterThan(0);
    expect(governing).toBeLessThan(0.9 * opposition);
  });

  it('mobilizes a weak PSOE against Vox, not one that has already recovered', () => {
    const base = { pp: 22, cs: 10, vox: 0.5, podemos: 12, abstain: 30 };
    const weak = january({ ...base, psoe: 16 }).rest; // ~26% of the rest-of-Spain vote
    const recovered = january({ ...base, psoe: 26 }); // ~37%
    expect(weak).toBeGreaterThan(1);
    expect(recovered.rest).toBeLessThan(0.05 * weak);
    // The gap is per constituency: Euskadi's weak PSE still mobilizes.
    expect(recovered.euskadi).toBeGreaterThan(0.5);
  });

  it('mobilizes less while the PSOE leads the Gobierno', () => {
    const base = { pp: 22, cs: 10, vox: 0.5, podemos: 12, abstain: 30, psoe: 16 };
    // Both under a left-wing PM, so Vox's surge (and the PSOE's cue) is the same size.
    const opposition = january(base, { spanish_pm_party: 'up', spanish_coalition: ['up'] }).rest;
    const governing = january(base, { spanish_pm_party: 'psoe', spanish_coalition: ['psoe'] }).rest;
    expect(governing).toBeGreaterThan(0);
    expect(governing).toBeLessThan(0.9 * opposition);
  });

  it('trades centre voters with Cs both ways, only where Cs runs and the rates exist', () => {
    const big = centre({ pp: 25, psoe: 35, cs: 10, abstain: 30 }, { cat_spa_relations: 5 });
    expect(big.cs).toBeGreaterThan(0); // a large PSOE loses centre voters to Cs
    expect(big.cs + big.psoe).toBeCloseTo(0, 12);
    const small = centre({ pp: 25, psoe: 15, cs: 20, abstain: 30 }, { cat_spa_relations: 5 });
    expect(small.psoe).toBeGreaterThan(0); // and wins them back from a large Cs
    expect(Object.values(centre({ pp: 25, psoe: 35, abstain: 40 })).every(n => n === 0)).toBe(true);
    for (const region of ['catalunya', 'euskadi', 'navarra'])
      expect(Object.values(centre({ pp: 25, psoe: 35, cs: 10, abstain: 30 }, {}, region)).every(n => n === 0), region).toBe(true);
  });

  it('lets Cs pull harder in the conflict and the PSOE pull back harder under a soft leader and after Cs collapses', () => {
    const support = { pp: 25, psoe: 30, cs: 15, abstain: 30 };
    const toCs = (overrides: Record<string, unknown>) => centre(support, { cat_spa_relations: 5, ...overrides }).cs;
    const base = toCs({});
    expect(toCs({ cat_spa_relations: 50 })).toBeLessThan(base);
    // Holding the Gobierno does not change the centre trade (it fit 2018-19 worse).
    expect(toCs({ spanish_coalition: ['psoe'], spanish_pm_party: 'psoe' })).toBeCloseTo(base, 12);
    expect(toCs({ psoe_leader: 'Susana Díaz' })).toBeLessThan(base);
    expect(toCs({ hidden_right_consolidation: true })).toBeLessThan(0);
  });

  it('sends part of a high PP corruption bleed to the PSOE without changing the PP loss', () => {
    const support = { pp: 30, psoe: 25, cs: 15, abstain: 30 };
    const low = corruption(support, { corruption_pp: 45 });
    expect(low.psoe).toBe(0);
    const high = corruption(support, { corruption_pp: 61 });
    expect(high.psoe).toBeGreaterThan(0);
    const without = corruption({ pp: 30, cs: 15, abstain: 40 }, { corruption_pp: 61 });
    expect(high.pp).toBeCloseTo(without.pp, 12);
    expect(high.cs).toBeLessThan(without.cs);
  });

  it('the barons revolt costs the PSOE a share of its own vote in each constituency', () => {
    const adapter = DendryAdapter.fromJSONText(game);
    adapter.beginGame([1, 2, 3, 4]);
    adapter.goToScene('root.start');
    const q = adapter.qualities as any;
    Object.assign(q, { player_party: 'erc', psoe_leader: 'Pedro Sánchez', psoe_barons_revolted: false, congreso_left_carrier: 'podemos' });
    const sup = (p: string, c: string) => Number(q[p + '_congreso_' + c + '_support'] || 0);
    const stocks = { psoe: 30, podemos: 15, cs: 10, abstain: 25, pp: 20 };
    for (const [p, v] of Object.entries(stocks)) q[p + '_congreso_rest_support'] = v;
    for (const [p, v] of Object.entries({ ...stocks, psoe: 10, pp: 40 })) q[p + '_congreso_valencia_support'] = v;
    const before = Object.fromEntries(['rest', 'valencia'].map(c => [c, Object.fromEntries(['psoe', 'podemos', 'cs', 'abstain'].map(p => [p, sup(p, c)]))]));
    adapter.goToScene('congreso_coalition_barons');
    expect(q.psoe_barons_revolted).toBe(true);
    for (const [c, psoe] of [['rest', 30], ['valencia', 10]] as const) {
      const d = (p: string) => sup(p, c) - before[c][p];
      expect(d('psoe'), c).toBeCloseTo(-0.14 * psoe, 10);
      expect(d('podemos'), c).toBeCloseTo(0.2 * 0.14 * psoe, 10);
      expect(d('abstain'), c).toBeCloseTo(0.7 * 0.14 * psoe, 10);
      expect(d('cs'), c).toBeCloseTo(0.1 * 0.14 * psoe, 10);
    }
  });
});

