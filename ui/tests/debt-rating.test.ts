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
  for (const party of q.parties) { q[party + '_parlament_s'] = 0; q[party + '_relations'] = 60; }
  Object.assign(q, {
    player_party: 'erc', player_in_jxsi: false, player_in_jxcat: false,
    cat_coalition: ['erc'], cat_coalition_support: [], cat_coalition_abstain: [],
    president_party: 'erc', economy_minister_party: 'erc', economy_minister: 'Test', economy_minister_gender: 'f',
    cat_caretaker_gov: false, erc_parlament_s: 80, ppc_parlament_s: 55, parlament_s_majority: 68,
    year: 2016, month: 3, week: 1, rubicon: false, government_budget: 30, party_resources: 30,
    fla_active: true, fla_escalated: false, fla_severe: false, fla_intervention_month: null, fla_exit_month: null,
    public_debt: 30, generalitat_surplus: -1, cat_spa_relations: 38,
    debt_rating: 6, debt_rating_announced: 6, fla_exit_trigger: false, roadmap_year: 2019,
    spanish_pm_party: 'pp', spanish_coalition: ['pp'],
    ...overrides,
  });
  return { adapter, q };
}
type Fixture = ReturnType<typeof setup>;
// One calendar month through post_event (engineTick, then the review block).
function passMonth(f: Fixture) {
  const before = f.q.year * 12 + f.q.month;
  f.q.month_actions = 1;
  f.adapter.goToScene('post_event');
  expect(f.q.year * 12 + f.q.month, 'a calendar month passed').toBe(before + 1);
}
function eligible(f: Fixture, id: string) {
  const scene = f.adapter.engine.game.scenes[id];
  expect(scene, id).toBeDefined();
  return f.adapter.engine._runPredicate(scene.viewIf, true);
}
function choiceState(f: Fixture, id: string) {
  const choice = f.adapter.engine.getCurrentChoices()!.find((c: any) => c.id === id);
  return choice ? (choice.canChoose ? 'choosable' : 'locked') : 'hidden';
}
function choose(f: Fixture, id: string) {
  const choices = f.adapter.engine.getCurrentChoices()!;
  const index = choices.findIndex((c: any) => c.id === id && c.canChoose);
  expect(index, id).toBeGreaterThanOrEqual(0);
  f.adapter.choose(index);
}

describe('credit rating review', () => {
  it('opens at BB for a new game', () => {
    const { q } = setup();
    const fresh = DendryAdapter.fromJSONText(gameText);
    fresh.beginGame([1, 2, 3, 4]);
    fresh.goToScene('root.start');
    expect((fresh.qualities as any).debt_rating).toBe(6);
    expect((fresh.qualities as any).fla_exit_month).toBeNull();
    expect(q.debt_rating).toBe(6);
  });

  it('moves one notch toward the target at a review month only', () => {
    const good = { public_debt: 20, generalitat_surplus: 1.5, cat_spa_relations: 60, debt_rating: 5 };
    const april = setup({ ...good, month: 3 });
    passMonth(april);
    expect(april.q.month).toBe(4);
    expect(april.q.debt_rating).toBe(6);
    const may = setup({ ...good, month: 4 });
    passMonth(may);
    expect(may.q.month).toBe(5);
    expect(may.q.debt_rating).toBe(5);
    // 7 - 0.8 - 4 - 0.99 rounds to 1: still one notch.
    const bad = setup({ public_debt: 34, generalitat_surplus: -4, cat_spa_relations: 5, month: 3 });
    passMonth(bad);
    expect(bad.q.debt_rating).toBe(5);
  });

  it('caps the target at Spain', () => {
    // Spain BBB- (8) until May 2014 (review of April 2013): the cap is 8 whatever the fundamentals.
    const capped = setup({ year: 2013, month: 3, public_debt: 15, generalitat_surplus: 2, cat_spa_relations: 80, debt_rating: 8 });
    passMonth(capped);
    expect(capped.q.debt_rating).toBe(8);
    const above = setup({ year: 2013, month: 3, public_debt: 15, generalitat_surplus: 2, cat_spa_relations: 80, debt_rating: 9 });
    passMonth(above);
    expect(above.q.debt_rating).toBe(8);
  });

  it('penalises FLA supervision', () => {
    // 7 - 0.6 - 1.5 + 0 = 4.9 at debt 33 (above the relaxation threshold), balance -1.5,
    // relations 38: target 5 without supervision, 4 (3.9) with it; 0.4 from the rounding edge.
    const plain = setup({ month: 3, public_debt: 33, generalitat_surplus: -1.5, debt_rating: 5 });
    passMonth(plain);
    expect(plain.q.debt_rating).toBe(5);
    const supervised = setup({ month: 3, public_debt: 33, generalitat_surplus: -1.5, debt_rating: 5, fla_escalated: true });
    passMonth(supervised);
    expect(supervised.q.debt_rating).toBe(4);
  });

  it('offers the FLA exit once, when the rating regains investment grade', () => {
    const good = { public_debt: 20, generalitat_surplus: 1.5, cat_spa_relations: 60 };
    const crossing = setup({ ...good, debt_rating: 7 });
    passMonth(crossing);
    expect(crossing.q.debt_rating).toBe(8);
    expect(crossing.q.fla_exit_trigger).toBe(true);
    const already = setup({ ...good, debt_rating: 8 });
    passMonth(already);
    expect(already.q.debt_rating).toBe(9);
    expect(already.q.fla_exit_trigger).toBe(false);
    const supervised = setup({ ...good, public_debt: 33, debt_rating: 7, fla_escalated: true, generalitat_surplus: 2.5 });
    passMonth(supervised);
    expect(supervised.q.debt_rating).toBe(8);
    expect(supervised.q.fla_exit_trigger).toBe(false);
  });

  it('announces a changed rating with the main-page news', () => {
    const f = setup({ month: 5, debt_rating: 5, debt_rating_announced: 6 });
    f.q.month_actions = 0;
    f.adapter.goToScene('post_event');
    if (!f.q.has_event && !f.q.has_election) {
      expect(f.q.debt_rating_announced).toBe(5);
      expect(String(f.q.historical_event)).toContain('BB-');
    } else {
      expect(f.q.debt_rating_announced).toBe(6);
    }
  });
});

describe('leaving and returning to the FLA', () => {
  it('lets a player holding Economy choose to leave or stay', () => {
    const f = setup({ debt_rating: 8, fla_exit_trigger: true });
    expect(eligible(f, 'fla_exit')).toBe(true);
    f.adapter.goToScene('fla_exit');
    expect(f.q.fla_exit_trigger).toBe(false);
    expect(f.q.fla_active).toBe(true);
    expect(choiceState(f, 'fla_exit.leave')).toBe('choosable');
    expect(choiceState(f, 'fla_exit.stay')).toBe('choosable');
    expect(choiceState(f, 'fla_exit.kept')).toBe('hidden');
    choose(f, 'fla_exit.leave');
    expect(f.q.fla_active).toBe(false);
    expect(f.q.fla_exit_month).toBe(2016 * 12 + 3);
  });

  it.each([
    ['jxsi', false], ['erc', false], ['cup', false], ['psc', true], ['csqp', true], ['cs', true],
  ])('an NPC %s conseller decides by profile (stays: %s)', (party, stays) => {
    const f = setup({ player_party: 'ppc', debt_rating: 8, fla_exit_trigger: true, economy_minister_party: party });
    f.adapter.goToScene('fla_exit');
    expect(f.q.fla_active).toBe(stays);
    expect(f.q.fla_exit_month).toBe(stays ? null : 2016 * 12 + 3);
    expect(choiceState(f, 'fla_exit.leave')).toBe('hidden');
    expect(choiceState(f, 'fla_exit.stay')).toBe('hidden');
    expect(choiceState(f, stays ? 'fla_exit.kept' : 'fla_exit.left')).toBe('choosable');
  });

  it('returns to the FLA on losing investment grade and drops the market premium', () => {
    const f = setup({ fla_active: false, fla_exit_month: 2015 * 12 + 3, debt_rating: 8, generalitat_surplus: -1 });
    expect(eligible(f, 'fla_return')).toBe(false);
    f.q.debt_rating = 7;
    expect(eligible(f, 'fla_return')).toBe(true);
    f.adapter.goToScene('fla_return');
    expect(f.q.fla_active).toBe(true);
    expect(f.q.fla_exit_month).toBeNull();
    const deficit = setup({ fla_active: false, fla_exit_month: 2015 * 12 + 3, debt_rating: 9, generalitat_surplus: -2 });
    expect(eligible(deficit, 'fla_return')).toBe(true);
  });

  it('prices the refinanced share of the stock at the market spread after leaving', () => {
    const f = setup({ debt_rating: 8 });
    const opening = JSON.stringify(f.q);
    const inFla = JSON.parse(opening);
    const out = JSON.parse(opening);
    Object.assign(out, { fla_active: false, fla_exit_month: 2016 * 12 + 3 - 24 });
    for (const q of [inFla, out]) { delete q.interest_bill; f.adapter.engine.gameLib.engineTick(q); }
    const premium = out.interest_bill / out.public_debt - inFla.interest_bill / inFla.public_debt;
    expect(premium).toBeCloseTo((1 - 0.85 ** 2) * 0.8 / 100, 6);
  });
});

describe('political reactions to the FLA exit', () => {
  // Fixture relations are 60 for every party; trust and Madrid relations are set explicitly.
  const base = { debt_rating: 8, fla_exit_trigger: true, independence_trust: 30, cat_spa_relations: 20,
    parlament_current_ciu: 'ciu', parlament_current_icv: 'icv', pdcat_split: false };
  const relations = (q: Record<string, any>) => Object.fromEntries(['erc', 'ciu', 'icv', 'cs', 'ppc', 'psc', 'cup'].map(p => [p, q[p + '_relations']]));

  it('an NPC exit reacts once: trust, Madrid under PP, parties (partners double)', () => {
    const f = setup({ ...base, player_party: 'psc', cat_coalition: ['ciu', 'erc'], economy_minister_party: 'ciu' });
    f.adapter.goToScene('fla_exit');
    expect(f.q.fla_active).toBe(false);
    expect(f.q.independence_trust).toBe(33);
    expect(f.q.cat_spa_relations).toBe(19);
    expect(relations(f.q)).toEqual({ erc: 64, ciu: 64, icv: 58, cs: 58, ppc: 59, psc: 60, cup: 60 });
  });

  it('a player exit skips the player party and leaves Madrid alone under the PSOE', () => {
    const f = setup({ ...base, spanish_pm_party: 'psoe', spanish_coalition: ['psoe'] });
    f.adapter.goToScene('fla_exit');
    choose(f, 'fla_exit.leave');
    expect(f.q.independence_trust).toBe(33);
    expect(f.q.cat_spa_relations).toBe(20);
    expect(relations(f.q)).toEqual({ erc: 60, ciu: 62, icv: 58, cs: 58, ppc: 59, psc: 60, cup: 60 });
    const card = setup({ ...base });
    card.adapter.goToScene('generalitat_economy_card');
    choose(card, 'generalitat_economy_card.leave_fla');
    expect(card.q.independence_trust).toBe(33);
    expect(card.q.cat_spa_relations).toBe(19);
    expect(relations(card.q)).toEqual({ erc: 60, ciu: 62, icv: 58, cs: 58, ppc: 59, psc: 60, cup: 60 });
  });

  it('a player who stays gets half the exit reaction, reversed; an NPC that stays gets none', () => {
    const f = setup({ ...base });
    f.adapter.goToScene('fla_exit');
    choose(f, 'fla_exit.stay');
    expect(f.q.fla_active).toBe(true);
    expect(f.q.independence_trust).toBe(29);
    expect(f.q.cat_spa_relations).toBe(20);
    expect(relations(f.q)).toEqual({ erc: 60, ciu: 59, icv: 61, cs: 61, ppc: 60, psc: 60, cup: 60 });
    const npc = setup({ ...base, player_party: 'ppc', economy_minister_party: 'psc' });
    npc.adapter.goToScene('fla_exit');
    expect(npc.q.independence_trust).toBe(30);
    expect(relations(npc.q)).toEqual({ erc: 60, ciu: 60, icv: 60, cs: 60, ppc: 60, psc: 60, cup: 60 });
  });

  it('inside JxSi the list partner takes the stay at double weight', () => {
    const f = setup({ ...base, player_in_jxsi: true, cat_coalition: ['jxsi'], economy_minister_party: 'jxsi',
      parlament_current_ciu: 'cdc', erc_in_jxsi: true, cdc_in_jxsi: true, cdc_relations: 60, jxsi_relations: 60 });
    f.adapter.goToScene('fla_exit');
    choose(f, 'fla_exit.stay');
    expect(f.q.independence_trust).toBe(29);
    expect([f.q.erc_relations, f.q.cdc_relations, f.q.icv_relations, f.q.cs_relations]).toEqual([60, 58, 61, 61]);
  });

  it('a forced return costs trust only after a voluntary exit', () => {
    const after = setup({ fla_active: false, fla_exit_month: 2015 * 12, debt_rating: 7, independence_trust: 30 });
    after.adapter.goToScene('fla_return');
    expect(after.q.independence_trust).toBe(27);
    const ordinary = setup({ fla_active: false, fla_exit_month: null, debt_rating: 7, independence_trust: 30 });
    ordinary.adapter.goToScene('fla_return');
    expect(ordinary.q.independence_trust).toBe(30);
  });
});

describe('public debt display', () => {
  it('ticks a trend arrow (up is bad) and shows the ratio as a number', () => {
    const f = setup({ generalitat_surplus: -3, public_debt: 30 });
    const opening = JSON.stringify(f.q);
    const rising = JSON.parse(opening);
    f.adapter.engine.gameLib.engineTick(rising);
    expect(rising.public_debt).toBeGreaterThan(30);
    expect(rising.public_debt_change).toContain('arrowdown.png');
    const falling = JSON.parse(opening);
    falling.generalitat_surplus = 1.5;
    f.adapter.engine.gameLib.engineTick(falling);
    expect(falling.public_debt).toBeLessThan(30);
    expect(falling.public_debt_change).toContain('arrowup.png');
    f.q.public_debt = 31.84;
    f.adapter.goToScene('status.government');
    expect(f.q.public_debt_dataviz).toBe('31.8');
  });
});

describe('Economy card financing', () => {
  it.each([
    [{ fla_active: true, fla_escalated: false }, 'choosable'],
    [{ fla_active: true, fla_escalated: true }, 'locked'],
    [{ fla_active: false, debt_rating: 8 }, 'choosable'],
    [{ fla_active: false, debt_rating: 7 }, 'locked'],
  ])('borrowing under %j is %s', (state, expected) => {
    const f = setup(state);
    f.adapter.goToScene('generalitat_economy_card');
    expect(choiceState(f, 'generalitat_economy_card.borrow')).toBe(expected);
  });

  it('keeps leaving the FLA open on the card at investment grade', () => {
    const junk = setup({ debt_rating: 7 });
    junk.adapter.goToScene('generalitat_economy_card');
    expect(choiceState(junk, 'generalitat_economy_card.leave_fla')).toBe('hidden');
    const supervised = setup({ debt_rating: 8, fla_escalated: true });
    supervised.adapter.goToScene('generalitat_economy_card');
    expect(choiceState(supervised, 'generalitat_economy_card.leave_fla')).toBe('hidden');
    const f = setup({ debt_rating: 8, fla_exit_trigger: true });
    f.adapter.goToScene('generalitat_economy_card');
    choose(f, 'generalitat_economy_card.leave_fla');
    expect(f.q.fla_active).toBe(false);
    expect(f.q.fla_exit_month).toBe(2016 * 12 + 3);
    expect(f.q.fla_exit_trigger).toBe(false);
  });
});
