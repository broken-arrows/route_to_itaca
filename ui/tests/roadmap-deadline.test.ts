import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { DendryAdapter } from '../src/engine/adapter';

const game = readFileSync('../out/game.json', 'utf8');
function setup(extra: Record<string, any> = {}) {
  const a = DendryAdapter.fromJSONText(game);
  a.beginGame([1, 2, 3, 4]);
  a.goToScene('root.start');
  const q = a.qualities as any;
  Object.assign(q, { player_party: 'erc', player_in_jxsi: false, player_in_jxcat: false,
    erc_in_jxsi: false, erc_in_jxcat: false, year: 2015, month: 3, week: 1 }, extra);
  return { a, q };
}
const offered = (frame: any, id: string) => frame.choices.some((c: any) => c.id === id && c.canChoose);
function advance(a: any, q: any) {
  const before = q.time;
  let frame = a.goToScene('debug_card.pass_time');
  for (let guard = 0; q.time === before && guard < 300; guard++) {
    const choices = frame.choices.map((c: any, i: number) => ({ ...c, index: i })).filter((c: any) => c.canChoose);
    const choice = choices.find((c: any) => c.id === 'post_event') || choices.find((c: any) => c.id === 'root') || choices[0];
    if (!choice) throw Error(`No continuation at ${frame.sceneId}`);
    frame = a.choose(choice.index);
  }
  expect(q.time).toBe(before + 1);
}

describe('Roadmap deadlines', () => {
  it('asks for a new deadline only after the broken-roadmap penalty expires', () => {
    const { a, q } = setup({ roadmap_year: 2014, broken_roadmap_trigger: true });
    a.goToScene('broken_roadmap');
    expect(q.roadmap_year).toBe(0);
    expect(q.broken_roadmap).toBe(1);
    expect(offered(a.goToScene('post_event.events_choice'), 'new_roadmap')).toBe(false);

    q.broken_roadmap_expires_countdown = 1;
    advance(a, q);
    expect(q.broken_roadmap).toBe(0);
    expect(offered(a.goToScene('post_event.events_choice'), 'new_roadmap')).toBe(true);
  });

  it('no longer offers an end-of-decade deadline', () => {
    const { a } = setup({ year: 2014, roadmap_year: 0, broken_roadmap: 0 });
    const event = a.goToScene('new_roadmap');
    expect(offered(event, 'new_roadmap.next_two_years')).toBe(true);
    expect(event.choices.some((c: any) => c.id === 'new_roadmap.decade_end')).toBe(false);
    const card = a.goToScene('roadmap_card.roadmap_setdate');
    expect(offered(card, 'roadmap_card.roadmap_setdate_next')).toBe(true);
    expect(card.choices.some((c: any) => c.id === 'roadmap_card.roadmap_setdate_decade')).toBe(false);
  });

  it('cannot quietly push the deadline to 2020', () => {
    const base = { year: 2016, erc_in_gob: false, erc_supporting: false, player_roadmap_change_trigger: true };
    const early = setup({ ...base, roadmap_year: 2018 });
    expect(offered(early.a.goToScene('roadmap_card.change_erc'), 'roadmap_card.push_roadmap_date')).toBe(true);
    const late = setup({ ...base, roadmap_year: 2019 });
    expect(offered(late.a.goToScene('roadmap_card.change_erc'), 'roadmap_card.push_roadmap_date')).toBe(false);
  });

  it('a within-the-decade 2012 resolution leaves the party to set its own deadline in 2013', () => {
    const { a, q } = setup({ year: 2012, month: 9, roadmap_year: 0 });
    a.goToScene('2012parlamentvote.decadeend');
    expect(q.roadmap_year).toBe(0);
    q.year = 2013; q.month = 1;
    expect(offered(a.goToScene('post_event.events_choice'), 'new_roadmap')).toBe(true);
  });
});
