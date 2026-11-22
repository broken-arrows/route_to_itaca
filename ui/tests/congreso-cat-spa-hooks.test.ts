import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { DendryAdapter } from '../src/engine/adapter';

const gameText = readFileSync(resolve(import.meta.dirname, '../../out/game.json'), 'utf8');

// Same opening as spanish-censure.test.ts: a PP Gobierno in mid-2017 with a
// winnable PSOE motion and ERC's 10 Congreso seats.
function setup(overrides: Record<string, unknown> = {}) {
  const adapter = DendryAdapter.fromJSONText(gameText);
  adapter.beginGame([1, 2, 3, 4]);
  adapter.goToScene('root.start');
  const q = adapter.qualities;
  for (const key of Object.keys(q)) if (key.endsWith('_congreso_s')) q[key] = 0;
  Object.assign(q, {
    player_party: 'erc', year: 2017, month: 6, time: 58, week: 1,
    month_actions: 0, month_actions_last: 0, rubicon: false,
    next_spanish_election_time: 94, censure_podemos_countdown: 6, censure_podemos_trigger: false,
    congreso_seats: { total: 350 }, congreso_s_majority: 176,
    congreso_parties: ['pp', 'psoe', 'up', 'podemos', 'erc', 'cup', 'pnv', 'pdcat', 'jxcat', 'cs', 'cc'],
    psoe_congreso_s: 100, up_congreso_s: 60, erc_congreso_s: 10, pnv_congreso_s: 6, pp_congreso_s: 174,
    spanish_pm: 'Mariano Rajoy', spanish_pm_party: 'pp', spanish_coalition: ['pp'], spa_caretaker_gov: false,
    psoe_leader: 'Pedro Sánchez', up_leader: 'Pablo Iglesias', up_leader_gender: 'm',
    corruption_pp: 70, cat_spa_relations: 40, party_resources: 10,
    psc_relations: 80, parlament_current_icv: 'icv', icv_relations: 80,
    parlament_current_ciu: 'pdcat', pdcat_roadmap: 2, pdcat_relations: 80,
    erc_in_jxsi: false, erc_in_jxcat: false, erc_in_gob: false, erc_supporting: false, jxcat_in_congreso: false,
    countdowns: [], ...overrides,
  });
  adapter.goToScene('post_event');
  return adapter;
}

function pick(adapter: DendryAdapter, id: string) {
  const frame = adapter.currentFrame();
  const index = frame.choices.findIndex(c => c.id === id);
  expect(index, id).toBeGreaterThanOrEqual(0);
  expect(frame.choices[index].canChoose, id).toBe(true);
  return adapter.choose(index);
}

describe('Congreso hooks on Catalonia-Spain relations', () => {
  it.each([
    ['congreso_coalition_progressive.progressive', 'congreso_coalition_progressive_talks'],
    ['congreso_coalition_progressive.psoe_minority', 'congreso_coalition_psoe_min_talks'],
  ])('adds 5 once when the player supports the %s investiture', (section, talks) => {
    const a = setup();
    const q = a.qualities;
    q.congreso_left_carrier = 'up';
    q[talks] = true;
    a.goToScene(section);
    expect(q.cat_spa_relations).toBe(40);
    pick(a, 'congreso_coalition_negotiation.cash');
    pick(a, 'congreso_coalition_negotiation.cash_dump');
    pick(a, 'congreso_coalition_negotiation.cash');
    expect(q.cat_spa_relations).toBe(40);
    pick(a, 'congreso_coalition_negotiation.resolve');
    expect(q.spanish_pm_party).toBe('psoe');
    expect(q.negotiated_cash_countdown).toBe(8);
    expect(q.cat_spa_relations).toBe(45);
  });

  it('does not reward an investiture the player was not needed for', () => {
    const a = setup();
    a.qualities.congreso_left_carrier = 'up';
    a.qualities.congreso_coalition_progressive_talks = false;
    a.goToScene('congreso_coalition_progressive.progressive');
    expect(a.qualities.spanish_pm_party).toBe('psoe');
    expect(a.qualities.cat_spa_relations).toBe(40);
  });

  it('caps the investiture bonus at 100', () => {
    const a = setup({ cat_spa_relations: 99 });
    a.qualities.congreso_left_carrier = 'up';
    a.qualities.congreso_coalition_progressive_talks = true;
    a.goToScene('congreso_coalition_progressive.progressive');
    pick(a, 'congreso_coalition_negotiation.resolve');
    expect(a.qualities.cat_spa_relations).toBe(100);
  });

  it('adds 5 once for a won censure the player voted for, even if the ballot is revisited', () => {
    const a = setup();
    pick(a, 'spanish_censure');
    expect(a.qualities.cat_spa_relations).toBe(40);
    pick(a, 'spanish_censure.support');
    expect(a.qualities.censure_won).toBe(true);
    expect(a.qualities.cat_spa_relations).toBe(45);
    a.goToScene('spanish_censure.vote');
    expect(a.qualities.cat_spa_relations).toBe(45);
  });

  it('counts a negotiated censure once, not again as an investiture', () => {
    const a = setup();
    pick(a, 'spanish_censure');
    pick(a, 'spanish_censure.negotiate');
    pick(a, 'congreso_coalition_negotiation.cash');
    expect(a.qualities.cat_spa_relations).toBe(40);
    pick(a, 'congreso_coalition_negotiation.resolve');
    expect(a.qualities.censure_won).toBe(true);
    expect(a.qualities.negotiated_cash_countdown).toBe(8);
    expect(a.qualities.cat_spa_relations).toBe(45);
  });

  it('gives nothing for a won censure without our yes, or a failed one with it', () => {
    const won = setup({ psoe_congreso_s: 110, pp_congreso_s: 164 });
    pick(won, 'spanish_censure');
    pick(won, 'spanish_censure.oppose');
    expect(won.qualities.censure_won).toBe(true);
    expect(won.qualities.cat_spa_relations).toBe(40);

    // Podemos protest motion that Díaz's PSOE votes down.
    const failed = setup({ psoe_leader: 'Susana Díaz', corruption_pp: 0,
      censure_podemos_trigger: true, censure_podemos_countdown: -1 });
    pick(failed, 'spanish_censure');
    expect(failed.qualities.censure_current.kind).toBe('podemos');
    pick(failed, 'spanish_censure.support');
    expect(failed.qualities.censure_won).toBe(false);
    expect(failed.qualities.cat_spa_relations).toBe(40);
  });

  it.each([
    ['borders', ['negotiated_borders_psoe']],
    ['cash', ['negotiated_cash']],
    ['education', ['negotiated_education']],
    ['funding', ['negotiated_funding_psoe']],
    ['police', ['negotiated_police_psoe']],
    ['ports', ['negotiated_ports_psoe']],
    ['renfe', ['negotiated_renfe_psoe']],
  ])('takes 4 once when the %s agreement breaks', (kind, timers) => {
    const a = setup({ spanish_pm_party: 'psoe', spanish_coalition: ['psoe'], congreso_agreement_lead_party: 'psoe',
      countdowns: [...timers] });
    const q = a.qualities;
    for (const timer of timers) Object.assign(q, { [timer + '_trigger']: true, [timer + '_countdown']: 0 });
    a.goToScene('congreso_agreement_' + kind);
    expect(q.cat_spa_relations).toBe(40);
    pick(a, `congreso_agreement_${kind}.broken`);
    expect(a.currentFrame().sceneId).toBe(`congreso_agreement_${kind}.broken_result`);
    expect(q.cat_spa_relations).toBe(36);
    expect(q.countdowns).toEqual([]);
    for (const timer of timers) expect(q[timer + '_trigger']).toBe(false);
  });

  it.each([
    ['in the Generalitat', { erc_in_gob: true }],
    ['supporting the Generalitat', { erc_supporting: true }],
  ])('adds 8 for an investiture or a won censure while %s', (_label, catalan) => {
    const investiture = setup(catalan);
    investiture.qualities.congreso_left_carrier = 'up';
    investiture.qualities.congreso_coalition_progressive_talks = true;
    investiture.goToScene('congreso_coalition_progressive.progressive');
    pick(investiture, 'congreso_coalition_negotiation.resolve');
    expect(investiture.qualities.cat_spa_relations).toBe(48);

    const censure = setup(catalan);
    pick(censure, 'spanish_censure');
    pick(censure, 'spanish_censure.support');
    expect(censure.qualities.censure_won).toBe(true);
    expect(censure.qualities.cat_spa_relations).toBe(48);
  });

  it.each(['borders', 'education', 'funding', 'police', 'ports', 'renfe'])(
    'takes 2 when the Congreso strikes down the %s agreement', (kind) => {
      const a = setup();
      a.goToScene(`congreso_agreement_${kind}.failed`);
      expect(a.currentFrame().sceneId).toBe(`congreso_agreement_${kind}.broken_result`);
      expect(a.qualities.cat_spa_relations).toBe(38);
    });

  it('floors the broken-agreement penalty at 0', () => {
    const a = setup({ cat_spa_relations: 1, countdowns: ['negotiated_cash'] });
    a.qualities.negotiated_cash_trigger = true;
    a.goToScene('congreso_agreement_cash');
    pick(a, 'congreso_agreement_cash.broken');
    expect(a.qualities.cat_spa_relations).toBe(0);
  });
});
