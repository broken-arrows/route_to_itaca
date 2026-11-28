import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DendryAdapter } from '../src/engine/adapter';
import { gameLib } from '../src/game-bindings';

const gameText = readFileSync(resolve(import.meta.dirname, '../../out/game.json'), 'utf8');
const scene = 'government_does_things';
const offices = ['president_party', 'vicepresident_party', 'economy_minister_party', 'health_minister_party',
  'education_minister_party', 'bnl_minister_party', 'territory_minister_party', 'foreign_minister_party', 'interior_minister_party'];
type LawLibrary = { registerLaw(q: Record<string, any>, definition: Record<string, any>): void };

function setup(overrides: Record<string, any> = {}) {
  const adapter = DendryAdapter.fromJSONText(gameText);
  adapter.beginGame([1, 2, 3, 4]);
  adapter.goToScene('root.start_menu');
  adapter.goToScene('root.start');
  const q = adapter.qualities as Record<string, any>;
  Object.assign(q, Object.fromEntries(offices.map(field => [field, 'erc'])), {
    player_party: 'erc', player_in_jxsi: false, player_in_jxcat: false,
    erc_in_jxsi: false, erc_in_jxcat: false, cup_in_jxsi: false, cup_in_jxcat: false,
    cat_coalition: ['ciu', 'erc'], cat_coalition_support: [], cat_coalition_abstain: [],
    president_party: 'ciu', health_minister_party: 'ciu', president: 'Artur Mas',
    parlament_current_ciu: 'ciu', parlament_current_icv: 'icv',
    ciu_ideology: 'Liberal-Conservatism, Pact-Pragmatism', ciu_relations: 60,
    year: 2013, month: 4, week: 1, time: 8, budget_year: 2013, budget_year_attempted: 2013, roadmap_year: 2015,
    cat_caretaker_gov: false, rubicon: false, party_resources: 4, government_budget: 7,
    generalitat_surplus: -1, social_dissent: 55, welfare_index: 70, unemployment: 14,
    healthcare_spending: -1, education_spending: -1, public_salary_level: 0, social_spending_cap: 0,
    healthcare_prepared_level: null, education_prepared_level: null, public_salary_prepared_level: null,
    coalition_policy_commitments: [], coalition_indy_commitments: [], active_mods: {}, mod_log: [],
    government_does_things_timer: 0, npc_government_initiative: null, budget_draft: null,
    budget_draft_origin: null, budget_parlament_trigger: false, budget_postponed_trigger: false,
    budget_postponed_countdown: 0, economy_cuts: 0, consultation_pending: false,
    burdens_goal: 4, burdens_time: 12, burdens_done: 0, burdens_broken: false,
    ...overrides,
  });
  // Existing cases isolate other policy agendas. Space-specific cases start it afresh.
  if (overrides.active_mods === undefined) {
    for (const id of ['space_agency', 'space_test'])
      (adapter.engine.gameLib as unknown as LawLibrary).registerLaw(q, {id, colour:'green', targets:{}});
  }
  for (const party of q.parties) for (const province of q.parlament_constituencies)
    for (const demo of q.parlament_demographics) q[`${party}_parlament_${province}_${demo}_support`] = 4;
  for (const province of q.parlament_constituencies) for (const demo of q.parlament_demographics) {
    q[`erc_parlament_${province}_${demo}_support`] = 20;
    q[`ciu_parlament_${province}_${demo}_support`] = 20;
    q[`cup_parlament_${province}_${demo}_support`] = 10;
    q[`abstain_parlament_${province}_${demo}_support`] = 20;
  }
  const errors = vi.spyOn(console, 'error').mockImplementation(() => {});
  function candidates() {
    const found = new Map<string, any>();
    const saved = q.npc_government_initiative;
    const timer = q.government_does_things_timer;
    const installedLibrary = adapter.engine.gameLib as unknown as typeof gameLib;
    const random = vi.spyOn(installedLibrary, 'random');
    for (let step = 0; step < 100; step++) {
      q.npc_government_initiative = null;
      q.government_does_things_timer = 0;
      random.mockReturnValue((step + 0.5) / 100);
      adapter.goToScene(scene);
      expect(errors.mock.calls.filter(call => String(call[0]).includes('action'))).toEqual([]);
      const item = q.npc_government_initiative;
      if (item) found.set(item.party + item.id, structuredClone(item));
    }
    random.mockRestore();
    q.npc_government_initiative = saved;
    q.government_does_things_timer = timer;
    return [...found.values()];
  }
  return { adapter, q, candidates, errors };
}

function due(f: ReturnType<typeof setup>) {
  f.q.government_does_things_timer = 0;
  f.adapter.goToScene(scene);
  expect(f.errors.mock.calls.filter(call => String(call[0]).includes('action'))).toEqual([]);
  return f.q.npc_government_initiative;
}

function propose(f: ReturnType<typeof setup>, field: string, to?: any, party?: string) {
  const candidate = f.candidates().find(item => item.field === field && (to === undefined || item.to === to) && (!party || item.party === party));
  expect(candidate, 'available ' + field + ' initiative').toBeDefined();
  f.q.npc_government_initiative = candidate;
  f.q.government_does_things_timer = 0;
  return f.adapter.goToScene(scene);
}

function answer(f: ReturnType<typeof setup>, name: string) {
  const frame = f.adapter.goToScene(scene);
  const index = frame.choices.findIndex(c => c.id === `${scene}.${name}`);
  expect(index).toBeGreaterThanOrEqual(0);
  expect(frame.choices[index].canChoose).toBe(true);
  f.adapter.choose(index);
  expect(f.errors.mock.calls.filter(call => String(call[0]).includes('action'))).toEqual([]);
}

afterEach(() => vi.restoreAllMocks());

describe('NPC space programme initiatives', () => {
  function programme(stage: number, holder = 'president_party') {
    const f = setup({ ...Object.fromEntries(offices.map(field => [field, 'erc'])), [holder]: 'ciu', active_mods:{} });
    const library = f.adapter.engine.gameLib as unknown as LawLibrary;
    if (stage >= 2) library.registerLaw(f.q, {id:'space_agency', colour:'green', targets:{}});
    if (stage >= 3) library.registerLaw(f.q, {id:'space_test', colour:'green', targets:{}});
    return f;
  }

  it.each([
    [1, 'education_minister_party'], [1, 'vicepresident_party'], [1, 'president_party'],
    [2, 'bnl_minister_party'], [2, 'vicepresident_party'], [2, 'president_party'],
  ])('advances tier %s through an NPC holding %s', (stage, holder) => {
    const f = programme(Number(stage), String(holder));
    const actions = f.candidates().filter(item => item.kind === 'space');
    expect(actions).toHaveLength(1);
    expect(actions[0]).toMatchObject({holder, to:stage, from:Number(stage) - 1, party:'ciu'});
    const budget = f.q.government_budget;
    propose(f, 'space_program', stage);
    answer(f, 'accept');
    const id = stage === 1 ? 'space_agency' : 'space_test';
    expect(f.q.active_mods[id].active).toBe(true);
    expect(f.q.active_mods[id].def.icon).toBe('img/space_icon.svg');
    expect(f.q.space_program).toBeUndefined(); // Progress lives in the project records.
    expect(f.q.government_budget).toBe(budget); // Ordinary NPC initiative cadence owns effort.
    if (stage === 1) expect(f.q.active_mods[id].def.targets.gdp_growth).toBe(0.02);
    if (stage === 2) {
      expect(f.q.space_test_countdown).toBe(3);
      expect(f.q.countdowns.filter((id: string) => id === 'space_test')).toHaveLength(1);
    }
    expect(f.candidates().filter(item => item.kind === 'space').some(item => item.to === stage)).toBe(false);
  });

  it.each([[1, 'bnl_minister_party'], [2, 'education_minister_party'],
    [3, 'bnl_minister_party'], [3, 'foreign_minister_party'], [3, 'vicepresident_party'], [3, 'president_party']])(
    'excludes tier %s when the NPC only holds %s', (stage, holder) => {
      const f = programme(Number(stage), String(holder));
      expect(f.candidates().some(item => item.kind === 'space')).toBe(false);
    },
  );

  it('leaves communications preparation to the player after an NPC test mission', () => {
    const f = programme(1);
    propose(f, 'space_program', 1); answer(f, 'accept');
    propose(f, 'space_program', 2); answer(f, 'accept');
    expect(f.candidates().some(item => item.kind === 'space')).toBe(false);
    (f.adapter.engine.game as any).tagLookup.event = {};
    (f.adapter.engine.game as any).tagLookup.election = {};
    for (let month = 0; month < 3; month++) {
      f.q.month_actions = 1;
      f.adapter.goToScene('post_event');
    }
    expect(f.q.active_mods.space_test.def.colour).toBe('green');
    expect(f.q.active_mods.space_test.def.targets.gdp_growth).toBe(0.03);
    expect(f.candidates().some(item => item.kind === 'space')).toBe(false);
    expect(f.q.active_mods.space_communications_proposal).toBeUndefined();
    f.q.generalitat_vp_timer = 0;
    const ministry = f.adapter.goToScene('generalitat_vp_card');
    const stage = ministry.choices.findIndex(choice => choice.id === 'generalitat_space_program.communications');
    expect(stage).toBeGreaterThanOrEqual(0);
    expect(ministry.choices[stage].canChoose).toBe(true);
    const providers = f.adapter.choose(stage);
    const provider = providers.choices.findIndex(choice => choice.id === 'generalitat_space_program.communications_russia');
    expect(provider).toBeGreaterThanOrEqual(0);
    expect(providers.choices[provider].canChoose).toBe(true);
    const budget = f.q.government_budget;
    f.adapter.choose(provider);
    expect(f.q.government_budget).toBe(budget - 1);
    expect(f.q.active_mods.space_communications_proposal.active).toBe(true);
    f.q.cat_coalition = ['ciu']; f.q.economy_minister_party = 'ciu';
    f.q.ciu_parlament_s = 100; f.q.erc_parlament_s = 0;
    f.q.budget_year = 2012; f.q.generalitat_surplus = 1;
    f.q.budget_parlament_trigger = true;
    f.adapter.goToScene('budget_trigger');
    expect(f.q.budget_draft.projects.space).toBe(true);
    expect(f.q.parlament_budget_can_pass).toBe(true);
    f.adapter.goToScene('parlament_budget.pass');
    expect(f.q.space_communications_countdown).toBe(6);
  });

  it('rejects an already queued NPC communications proposal', () => {
    const f = programme(2);
    propose(f, 'space_program', 2);
    Object.assign(f.q.npc_government_initiative, {to:3, from:2});
    (f.adapter.engine.gameLib as unknown as LawLibrary).registerLaw(f.q, {id:'space_test', colour:'green', targets:{}});
    const test = structuredClone(f.q.active_mods.space_test);
    const budget = f.q.government_budget;
    answer(f, 'accept');
    expect(f.q.active_mods.space_communications_proposal).toBeUndefined();
    expect(f.q.active_mods.space_test).toEqual(test);
    expect(f.q.government_budget).toBe(budget);
  });

  it.each(['jxsi', 'jxcat'])('uses the NPC constituent of %s and excludes player-appointed ministers', list => {
    const f = setup({ ...Object.fromEntries(offices.map(field => [field, list])),
      ...Object.fromEntries(offices.map(field => [field.replace(/_party$/, '_affiliation'), 'erc'])),
      active_mods:{}, cat_coalition:[list], [`player_in_${list}`]:true,
      [`erc_in_${list}`]:true, education_minister_affiliation:'cdc' });
    const candidates = f.candidates().filter(item => item.kind === 'space');
    expect(candidates).toHaveLength(1);
    expect(candidates[0]).toMatchObject({party:list, policyParty:'cdc', holder:'education_minister_party'});
    propose(f, 'space_program', 1, list);
    answer(f, 'accept');
    expect(f.q.active_mods.space_agency.active).toBe(true);
    f.q.active_mods = {};
    f.q.education_minister_affiliation = 'erc';
    expect(f.candidates().some(item => item.kind === 'space')).toBe(false);
  });

  it('rechecks stale initiatives and permits persuasion to stop a mission', () => {
    const f = programme(1);
    propose(f, 'space_program', 1);
    f.q.cat_caretaker_gov = true;
    answer(f, 'accept');
    expect(f.q.active_mods.space_agency).toBeUndefined();
    f.q.cat_caretaker_gov = false;
    propose(f, 'space_program', 1);
    answer(f, 'stop');
    expect(f.q.active_mods.space_agency).toBeUndefined();
    propose(f, 'space_program', 1);
    (f.adapter.engine.gameLib as unknown as LawLibrary).registerLaw(f.q, {id:'space_agency', colour:'green', targets:{}});
    const law = f.q.active_mods.space_agency;
    answer(f, 'accept');
    expect(f.q.active_mods.space_agency).toBe(law);
  });
});

describe('NPC cabinet scheduling', () => {
  it.each(['cabinet', 'external_support'])('permits an aged %s agreement breach without erasing the promise', scope => {
    const f=setup({healthcare_spending:0,coalition_policy_commitments:[{kind:'healthcare_spending',target:0,
      scope,signatories:['ciu','erc'],status:'applied',agreed_month:2013*12+4-17}],
      ...(scope==='external_support'?{cat_coalition:['ciu'],cat_coalition_support:['erc']}: {})});
    expect(f.candidates().some(item=>item.kind==='cut')).toBe(false);
    f.q.month=5;
    propose(f,'healthcare_spending',-1);
    expect(f.q.npc_government_breaks_agreement).toBe(true);
    answer(f,'accept');
    expect(f.q.healthcare_spending).toBe(-1);
    expect(f.q.coalition_policy_commitments[0]).toMatchObject({status:'broken',target:0});
    expect(f.q.ciu_relations).toBe(55);
    expect(f.q.coalition_rupture_recheck).toBe(true);
    expect(f.q.npc_government_outcome).toContain('investiture agreement');
    if(scope==='external_support') expect(f.q.cat_coalition_support).toContain('erc');
  });

  it('shares the CiU cut cooldown across ministries and persists it through save/load', () => {
    const f=setup({education_minister_party:'ciu',economy_minister_party:'ciu',territory_minister_party:'ciu'});
    propose(f,'healthcare_spending',-2);
    answer(f,'accept');
    const cooldown=f.q.npc_austerity_timer;
    expect(cooldown).toBe(12);
    expect(f.q.timers.filter((id:string)=>id==='npc_austerity')).toHaveLength(1);
    const loaded=DendryAdapter.fromJSONText(gameText);
    loaded.importStateJSON(f.adapter.exportStateJSON());
    expect(loaded.qualities.npc_austerity_timer).toBe(cooldown);
    expect(f.candidates().some(item=>item.kind==='cut')).toBe(false);
    expect(f.candidates().some(item=>item.kind!=='cut')).toBe(true);
    propose(f,'territory_renewables',1);
    answer(f,'accept');
    expect(f.q.npc_austerity_timer).toBe(cooldown);
    f.q.npc_austerity_timer=1;
    expect(f.candidates().some(item=>item.kind==='cut')).toBe(false);
    f.q.npc_austerity_timer=0;
    expect(f.candidates().some(item=>item.field==='education_spending' && item.kind==='cut')).toBe(true);
  });

  it.each([[5, 10], [6, 11], [7, 12]])('reuses a %s-month initiative interval for a %s-month CiU cooldown', (interval, cooldown) => {
    const f = setup();
    propose(f, 'healthcare_spending', -2);
    vi.spyOn(f.adapter.engine.gameLib as unknown as typeof gameLib, 'governmentInitiativeTimer').mockReturnValue(interval);
    answer(f, 'accept');
    expect(f.q.npc_austerity_timer).toBe(cooldown);
  });

  it('starts no cut cooldown for stopped proposals and revalidates a queued cut', () => {
    const f=setup();
    due(f); answer(f,'stop');
    expect(f.q.npc_austerity_timer||0).toBe(0);
    propose(f,'healthcare_spending',-2);
    f.q.npc_austerity_timer=3;
    f.adapter.goToScene(`${scene}.accept`);
    expect(f.q.healthcare_spending).toBe(-1);
    expect(f.q.npc_austerity_timer).toBe(3);
    expect(f.errors.mock.calls.filter(call=>String(call[0]).includes('action'))).toEqual([]);
  });

  it('submits an aged tax-agreement breach to the ordinary budget vote without silently restoring the old target', () => {
    const f=setup({economy_minister_party:'ciu',generalitat_surplus:0.5,tax_policy_level:2,
      year:2014,budget_year:2013,budget_year_attempted:2013,
      coalition_policy_commitments:[{kind:'tax_policy_level',target:2,scope:'external_support',
        signatories:['ciu','erc'],status:'applied',agreed_month:2012*12+10}]});
    propose(f,'tax_policy_level',1);
    answer(f,'accept');
    expect(f.q.budget_draft.tax_policy_level).toBe(1);
    expect(f.q.tax_policy_level).toBe(2);
    expect(f.q.coalition_policy_commitments[0].status).toBe('applied');
  });
  it('scales intervals with control, caps jitter at twelve and uses joint-list shares instead of offices', () => {
    const f = setup();
    const lib = f.adapter.engine.gameLib as any;
    // The timer uses its library-local stream, so sample all three jitter outcomes.
    Object.assign(f.q, Object.fromEntries(offices.map(field => [field, 'ciu'])));
    expect(lib.governmentPlayerControl(f.q)).toBe(0);
    expect(new Set(Array.from({length: 100}, () => lib.governmentInitiativeTimer(f.q)))).toEqual(new Set([5, 6, 7]));
    Object.assign(f.q, Object.fromEntries(offices.map(field => [field, 'erc'])));
    expect(lib.governmentPlayerControl(f.q)).toBe(1);
    expect(new Set(Array.from({length: 100}, () => lib.governmentInitiativeTimer(f.q)))).toEqual(new Set([11, 12]));
    for (const list of ['jxsi', 'jxcat']) {
      Object.assign(f.q, {cat_coalition: [list], ['player_in_' + list]: true,
        ['cup_in_' + list]: true, [list + '_cup_formation_num']: 20, [list + '_formation_num']: 50});
      expect(lib.governmentPlayerControl(f.q)).toBeCloseTo(0.4);
      f.q.player_party = 'cup';
      expect(lib.governmentPlayerControl(f.q)).toBeCloseTo(0.2);
      f.q.player_party = 'erc';
    }
  });
  it.each(['jxsi', 'jxcat'])('appoints CUP education and territory ministers in %s with leader fallbacks', list => {
    for (const leader of ['David Fernàndez', 'Anna Gabriel', 'Mireia Boya']) {
      const f = setup({cup_leader: leader, ['cup_in_' + list]: true, ['erc_in_' + list]: true,
        jxsi_formation_num: 50, parlament_coalition_proposal_president: list,
        parlament_coalition_proposal_vp: list});
      f.adapter.engine.state.jumpSceneId = 'generalitat_coalition_card';
      for (const office of ['economy', 'interior', 'health', 'education', 'territory', 'foreign', 'bnl'])
        f.q['parlament_coalition_proposal_' + office] = list;
      f.adapter.goToScene('parlament_coalition_setnames');
      expect(f.q.parlament_coalition_proposal_education_name).toBe(leader === 'Anna Gabriel' ? 'Dolors Sabater' : 'Anna Gabriel');
      expect(f.q.parlament_coalition_proposal_territory_name).toBe(leader === 'Mireia Boya' ? 'Sergi Saladié' : 'Mireia Boya');
      expect(f.q.parlament_coalition_proposal_education_affiliation).toBe('cup');
      expect(f.q.parlament_coalition_proposal_territory_affiliation).toBe('cup');
      expect(f.q.parlament_coalition_proposal_territory_gender).toBe(leader === 'Mireia Boya' ? 'm' : 'f');
      expect(f.q.parlament_coalition_proposal_health_affiliation).toBe('erc');
      f.q.cat_coalition = [list];
      f.q[list + '_parlament_s'] = 70;
      f.adapter.goToScene('parlament_coalition_resolve');
      expect(f.q.education_minister_affiliation).toBe('cup');
      expect(f.q.territory_minister_affiliation).toBe('cup');
      expect(f.q.health_minister_affiliation).toBe('erc');
      expect(f.q.education_minister_party).toBe(list);
      f.adapter.engine.state.jumpSceneId = 'generalitat_coalition_card';
      f.q.parlament_coalition_proposal_territory = 'cup';
      f.adapter.goToScene('parlament_coalition_setnames');
      expect(f.q.parlament_coalition_proposal_territory_affiliation).toBeNull();
      expect(f.q.parlament_coalition_proposal_territory_gender).toBe('f');
      expect(f.errors.mock.calls.filter(call => String(call[0]).includes('action'))).toEqual([]);
    }
  });
  it('uses actual constituent profiles and excludes the player’s ministers inside a joint list', () => {
    const f = setup({player_party: 'cup', player_in_jxsi: true, cup_in_jxsi: true, erc_in_jxsi: true,
      cat_coalition: ['jxsi'], ...Object.fromEntries(offices.map(field => [field, 'jxsi'])),
      ...Object.fromEntries(offices.map(field => [field.replace(/_party$/, '_affiliation'), 'cup'])),
      health_minister_affiliation: 'erc', erc_ideology: 'Social Democracy, Pragmatic Independence',
      cup_ideology: 'Anticapitalism, Unilateralism', jxsi_ideology: 'National Coalition, Pragmatic Independence',
      jxsi_formation_num: 50, jxsi_cup_formation_num: 20});
    const proposals = f.candidates();
    expect(proposals.length).toBeGreaterThan(0);
    expect(proposals.every(item => item.holder === 'health_minister_party' && item.policyParty === 'erc')).toBe(true);
    expect(proposals.some(item => item.field === 'healthcare_spending' && item.to === 0)).toBe(true);
    expect(proposals.some(item => item.kind === 'cut')).toBe(false);
  });
  it('selects only on arrival, preserves a proposal across save/load and uses no scheduling scratch state', () => {
    const f = setup();
    const frame = f.adapter.goToScene('post_event');
    expect(frame.choices.some(c => c.id === scene)).toBe(true);
    expect(f.q.npc_government_initiative).toBeNull();
    due(f);
    const proposal = structuredClone(f.q.npc_government_initiative);
    const loaded = DendryAdapter.fromJSONText(gameText);
    loaded.importStateJSON(f.adapter.exportStateJSON());
    loaded.goToScene(scene);
    expect((loaded.qualities as any).npc_government_initiative).toEqual(proposal);
    for (const key of ['candidates','owners','cabinet','controlled','signature','live_signature','parties'])
      expect(f.q['npc_government_' + key]).toBeUndefined();
  });
  it('uses the same event during Rubicon', () => {
    const f = setup({ rubicon:true });
    expect(due(f)?.party).toBe('ciu');
    answer(f, 'accept');
    expect(f.q.healthcare_spending).toBe(-2);
  });
  it('hides for caretakers and player-only cabinets', () => {
    for (const overrides of [{cat_caretaker_gov:true}, {cat_coalition:['erc'], president_party:'erc', health_minister_party:'erc'}]) {
      const f = setup(overrides);
      const frame = f.adapter.goToScene('post_event');
      expect(frame.choices.some(c => c.id === scene)).toBe(false);
    }
  });
  it.each(['jxsi', 'jxcat'])('allows %s initiatives while retaining player ministry access and influence', list => {
    const f = setup({cat_coalition:[list], ...Object.fromEntries(offices.map(field => [field,list])),
      ['player_in_' + list]:true, ['erc_in_' + list]:true, ['cdc_in_' + list]:true,
      [list + '_ideology']:'National Coalition, Pragmatic Independence',
      parlament_current_ciu:'cdc', cdc_relations:65,
      cdc_ideology:'Liberal-Conservatism, Pact-Pragmatism', jxsi_formation_num:40, jxcat_leader_party:'cdc'});
    const newspaper = f.adapter.goToScene('post_event.events_choice');
    expect(newspaper.choices.some(c => c.id === scene)).toBe(true);
    expect(f.adapter.goToScene('generalitat_health_card').sceneId).toBe('generalitat_health_card');
    propose(f, 'healthcare_spending', -2, list);
    expect(f.q.npc_government_can_influence).toBe(true);
    answer(f, 'stop');
    expect(f.q.party_resources).toBe(3);
    expect(f.q.healthcare_spending).toBe(-1);
    propose(f, 'healthcare_spending', -2, list);
    answer(f, 'accept');
    expect(f.q.healthcare_spending).toBe(-2);
    expect(f.q.active_mods.healthcare_copaid.active).toBe(true);
  });
  describe.each(['jxsi', 'jxcat'])('%s initiative counterparts', list => {
    function joint(overrides: Record<string, any> = {}) {
      return setup({cat_coalition:[list], ...Object.fromEntries(offices.map(field => [field,list])),
        ...Object.fromEntries(offices.map(field => [field.replace(/_party$/, '_affiliation'),'cdc'])),
        ['player_in_' + list]:true, ['erc_in_' + list]:true, ['cdc_in_' + list]:true,
        [list + '_ideology']:'National Coalition, Pragmatic Independence',
        [list + '_relations']:undefined, parlament_current_ciu:'cdc', cdc_relations:65,
        cdc_ideology:'Liberal-Conservatism, Pact-Pragmatism', jxsi_formation_num:40,
        jxcat_formation_num:40, jxcat_leader_party:'cdc', ...overrides});
    }

    it.each(['cdc', 'dl', 'pdcat'])('uses the current %s constituent for internal persuasion and protest', constituent => {
      const f = joint({parlament_current_ciu:constituent, [constituent + '_relations']:65});
      propose(f, 'healthcare_spending', -2, list);
      expect(f.q.npc_government_initiative).toMatchObject({party:list, policyParty:'cdc'});
      expect(f.q.npc_government_party).toBe(constituent);
      expect(f.q.npc_government_can_protest).toBe(true);
      answer(f, 'stop');
      expect(f.q.party_resources).toBe(3);
      expect(f.q.healthcare_spending).toBe(-1);
      propose(f, 'healthcare_spending', -2, list);
      answer(f, 'protest');
      expect(f.q[constituent + '_relations']).toBe(60);
      expect(f.q[list + '_relations']).toBeUndefined();
      expect(f.q.healthcare_spending).toBe(-2);
    });

    // On Hard, persuasion below 65 relations costs 2 (Normal charges 1 from 55).
    it('uses ERC relations for a CUP member responding to an ERC minister', () => {
      const f = joint({player_party:'cup', ['cup_in_' + list]:true, erc_relations:60, difficulty:1,
        health_minister_affiliation:'erc', erc_ideology:'Social Democracy, Pragmatic Independence'});
      propose(f, 'healthcare_spending', 0, list);
      expect(f.q.npc_government_party).toBe('erc');
      answer(f, 'stop');
      expect(f.q.party_resources).toBe(2);
      expect(f.q.healthcare_spending).toBe(-1);
    });

    it('keeps internal persuasion locked when constituent relations are low despite a friendly list', () => {
      const f = joint({cdc_relations:54, [list + '_relations']:80});
      const frame = propose(f, 'healthcare_spending', -2, list);
      expect(frame.choices.find(c => c.id.endsWith('.stop'))?.canChoose).toBe(false);
      expect(f.q.npc_government_can_protest).toBe(true);
      expect(f.q.npc_government_stop_blocker).toContain('cdc');
    });

    it.each(['cabinet', 'support', 'opposition'])('keeps the list as counterpart for a CUP outsider in %s', role => {
      const f = joint({player_party:'cup', ['player_in_' + list]:false,
        [list + '_relations']:65, cdc_relations:10,
        cat_coalition:role === 'cabinet' ? [list,'cup'] : [list],
        cat_coalition_support:role === 'support' ? ['cup'] : []});
      propose(f, 'healthcare_spending', -2, list);
      expect(f.q.npc_government_party).toBe(list);
      expect(f.q.npc_government_can_stop).toBe(role !== 'opposition');
      if (role !== 'opposition') {
        answer(f, 'stop');
        expect(f.q.party_resources).toBe(3);
        propose(f, 'healthcare_spending', -2, list);
      }
      answer(f, 'protest');
      expect(f.q[list + '_relations']).toBe(60);
      expect(f.q.cdc_relations).toBe(10);
      expect(f.q.healthcare_spending).toBe(-2);
    });

    it('restores a missing external list relation from its current CDC constituent', () => {
      const f = joint({player_party:'cup', ['player_in_' + list]:false,
        parlament_current_ciu:'pdcat', pdcat_relations:65, cat_coalition_support:['cup']});
      propose(f, 'healthcare_spending', -2, list);
      expect(f.q.npc_government_party).toBe(list);
      answer(f, 'stop');
      expect(f.q.party_resources).toBe(3);
      propose(f, 'healthcare_spending', -2, list);
      answer(f, 'protest');
      expect(f.q[list + '_relations']).toBe(60);
      expect(f.q.pdcat_relations).toBe(65);
    });

    it('keeps an existing low external list relation despite friendly constituents', () => {
      const f = joint({player_party:'cup', ['player_in_' + list]:false,
        [list + '_relations']:54, cdc_relations:80, cat_coalition_support:['cup']});
      const frame = propose(f, 'healthcare_spending', -2, list);
      expect(frame.choices.find(c => c.id.endsWith('.stop'))?.canChoose).toBe(false);
      expect(f.q[list + '_relations']).toBe(54);
    });
  });
  it('falls back and restarts the timer when the selected minister has no applicable proposal', () => {
    const f = setup({health_minister_party:'erc'});
    expect(due(f)).toBeNull();
    expect(f.q.government_does_things_timer).toBeGreaterThanOrEqual(8);
    expect(f.adapter.engine.state.sceneId).toBe(scene + '.fallback');
  });
  it('selects among NPC cabinet parties and excludes formal supporters and the player', () => {
    const f = setup({cat_coalition:['erc','psc','icv'],cat_coalition_support:['cup'],
      president_party:'psc',health_minister_party:'psc',education_minister_party:'icv',
      psc_ideology:'Social Democracy, Federalism',icv_ideology:'Green Left, Plurinationalism'});
    expect(new Set(f.candidates().map(item => item.party))).toEqual(new Set(['psc','icv']));
  });
  it('resolves successor aliases and independent appointments to the president', () => {
    const f = setup({cat_coalition:['ciu','erc'],parlament_current_ciu:'cdc',president_party:'ciu',
      health_minister_party:'indp.',cdc_ideology:'Liberal-Conservatism, Pact-Pragmatism'});
    expect(due(f)).toMatchObject({party:'cdc',holder:'health_minister_party',field:'healthcare_spending'});
  });
  it('keeps a feasible pending proposal when only its selection weight changes', () => {
    const f = setup();
    due(f);
    f.q.generalitat_surplus = 1;
    answer(f, 'accept');
    expect(f.q.healthcare_spending).toBe(-2);
  });
  it('repeated synchronization preserves law ramps and does not award rewards again', () => {
    const f = setup({cat_coalition:['cdc'], ...Object.fromEntries(offices.map(field => [field,'cdc'])),
      parlament_current_ciu:'cdc',cdc_ideology:'Centre-right Liberalism, Pragmatic Independence'});
    propose(f, 'economy_atc_level', 1);
    answer(f, 'accept');
    (gameLib as any).engineTick(f.q);
    const law = structuredClone(f.q.active_mods.economy_atc1);
    const votes = f.q.cdc_parlament_barcelona_middle_support;
    const burdens = f.q.burdens_done;
    f.adapter.goToScene('generalitat_setpolicy');
    f.adapter.goToScene('generalitat_setpolicy');
    expect(f.q.active_mods.economy_atc1).toEqual(law);
    expect(f.q.cdc_parlament_barcelona_middle_support).toBe(votes);
    expect(f.q.burdens_done).toBe(burdens);
  });
  it('delivers the initiative in the newspaper after an actual monthly tick', () => {
    const f = setup();
    f.q.government_does_things_timer = 1;
    f.q.cup_leadership_timer = 30;
    f.q.month_actions = 1;
    const frame = f.adapter.goToScene('post_event');
    expect(f.q.month, JSON.stringify(frame.choices.map(c => c.id))).toBe(5);
    expect(f.q.npc_government_initiative).toBeNull();
    expect(frame.choices.some(c => c.id === scene)).toBe(true);
    const proposal = structuredClone(f.q.npc_government_initiative);
    const timer = f.q.government_does_things_timer;
    f.adapter.goToScene('post_event');
    expect(f.q.month).toBe(5);
    expect(f.q.government_does_things_timer).toBe(timer);
    expect(f.q.npc_government_initiative).toEqual(proposal);
    expect(f.errors.mock.calls.filter(call => String(call[0]).includes('action'))).toEqual([]);
  });

  it('preserves unread dated news before an initiative can advance the month', () => {
    const f = setup({ month: 1, time: 5 });
    f.q.government_does_things_timer = 1;
    f.q.month_actions = 1;
    const frame = f.adapter.goToScene('post_event');
    expect(f.q.month).toBe(1);
    expect(f.q.government_does_things_timer).toBe(1);
    expect(frame.choices.some(c => c.id === 'barcenas_leak')).toBe(true);
    expect(f.q.npc_government_initiative).toBeNull();
  });
});

describe('NPC ideology, portfolios and agreements', () => {
  it('prioritizes CiU Education over Health in a coalition and records its polling places', () => {
    const f = setup({ cat_coalition: ['psc', 'ciu', 'erc'], president_party: 'psc',
      education_minister_party: 'ciu', parlament_non_binding_consultations: true, consultation_pending: true });
    const random = vi.spyOn(f.adapter.engine.gameLib as unknown as typeof gameLib, 'random').mockReturnValue(0.1);
    expect(due(f)).toMatchObject({ party: 'ciu', field: 'consultation_education_preparations', to: 2, weight: 1000 });
    // Our own consultation: welcomed, and neither protest nor persuasion is offered or accepted.
    const frame = f.adapter.goToScene(scene);
    expect(f.q.npc_government_welcome).toBe(true);
    expect(frame.choices.find(c => c.id === `${scene}.accept`)?.title).toBe('A welcome initiative!');
    expect(frame.choices.some(c => c.id === `${scene}.protest` || c.id === `${scene}.stop`)).toBe(false);
    expect(f.q.npc_government_can_protest).toBe(false);
    expect(f.q.npc_government_can_stop).toBe(false);
    answer(f, 'accept');
    expect(f.q.consultation_education_preparations).toBe(2);
    expect(f.q.consultation_health_preparations).toBe(0);
    expect(f.q.party_resources).toBe(4);
    expect(f.q.burdens_done).toBe(1);
    expect(due(f)?.kind).not.toBe('consultation_preparation');
    random.mockRestore();
    f.adapter.goToScene('nonbinding_consultation');
    expect(f.q.consultation_preparation).toBe(6);
  });

  it.each(['jxsi', 'jxcat'])('uses CiU Health ahead of the question when a partner holds Education in %s', list => {
    const f = setup({ cat_coalition: [list], [`player_in_${list}`]: true, [`erc_in_${list}`]: true,
      ...Object.fromEntries(offices.map(field => [field, list])), education_minister_affiliation: 'erc',
      health_minister_affiliation: 'cdc', parlament_non_binding_consultations: true, question_of_the_question_countdown: 2 });
    delete f.q.consultation_health_preparations;
    expect(due(f)).toMatchObject({ policyParty: 'cdc', field: 'consultation_health_preparations', from: 0, to: 1 });
    answer(f, 'accept');
    expect(f.q.consultation_health_preparations).toBe(1);
    expect(f.q.consultation_education_preparations).toBe(0);
  });

  it('drops a pending preparation on polling day or when CiU loses both ministries', () => {
    const f = setup({ parlament_non_binding_consultations: true, consultation_pending: true });
    expect(due(f)).toMatchObject({ kind: 'consultation_preparation', holder: 'health_minister_party' });
    f.q.consultation_day_trigger = true;
    answer(f, 'accept');
    expect(f.q.consultation_health_preparations).toBe(0);
    f.q.consultation_day_trigger = false;
    f.q.health_minister_party = 'erc';
    expect(due(f)?.kind).not.toBe('consultation_preparation');
  });

  it.each([[-0.01, 2], [-0.5, 3], [-1, 6], [-2.3, 13.8], [-5, 30]])
  ('weights CiU service and pay cuts at surplus %s with weight %s', (surplus, weight) => {
    const f = setup({ education_minister_party: 'ciu', economy_minister_party: 'ciu',
      generalitat_surplus: surplus });
    const cuts = f.candidates().filter(item => item.kind === 'cut');
    expect(cuts.map(item => item.field).sort()).toEqual([
      'education_spending', 'healthcare_spending', 'public_salary_level',
    ]);
    for (const cut of cuts) expect(cut.weight).toBeCloseTo(weight);
  });

  it('scales moderate-left cuts while retaining their stricter deficit threshold', () => {
    const f = setup({ ciu_ideology: 'Social Democracy, Federalism', generalitat_surplus: -2 });
    expect(f.candidates().some(item => item.kind === 'cut')).toBe(false);
    f.q.generalitat_surplus = -3;
    const cut = f.candidates().find(item => item.kind === 'cut');
    expect(cut).toMatchObject({ field: 'healthcare_spending', to: -2, weight: 3 });
  });

  it.each([0, 0.5])('does not propose CiU cuts without a deficit at surplus %s', surplus => {
    const f = setup({ generalitat_surplus: surplus });
    expect(f.candidates().some(item => item.kind === 'cut')).toBe(false);
  });

  it('does not reopen a budget already attempted this year', () => {
    const f = setup({ economy_minister_party: 'ciu', budget_year: 2012, budget_year_attempted: 2013,
      ciu_ideology: 'Social Democracy, Federalism' });
    expect(f.candidates().some((item: any) => item.kind === 'budget')).toBe(false);
  });
  it('uses a party’s changed ideology and only its own ministry', () => {
    const f = setup();
    expect(f.candidates().map((item: any) => item.field)).toEqual(['healthcare_spending']);
    f.q.ciu_ideology = 'Social Democracy, Federalism';
    expect(f.candidates().some((item: any) => item.field === 'healthcare_spending' && item.to === 0)).toBe(true);
    expect(f.candidates().some((item: any) => item.kind === 'cut')).toBe(false);
    expect(f.candidates().every((item: any) => f.q[item.holder] === 'ciu')).toBe(true);
  });

  it.each(['cabinet', 'external_support'])('excludes cuts breaching a %s agreement and postpones empty agendas', scope => {
    const f = setup({ coalition_policy_commitments: [{ kind: 'healthcare_spending', target: 0, scope,
      signatories: ['ciu', 'erc'], status: 'pending_budget' }] });
    expect(due(f)).toBeNull();
    expect(f.q.government_does_things_timer).toBeGreaterThanOrEqual(8);
    expect(f.q.healthcare_spending).toBe(-1);
  });

  it('keeps socioeconomic and territorial preferences independent', () => {
    const f = setup({ cat_coalition: ['psc'], ...Object.fromEntries(offices.map(field => [field, 'psc'])),
      psc_ideology: 'Anticapitalism, Centralism' });
    expect(f.candidates().some((item: any) => item.kind === 'inspection')).toBe(true);
    expect(f.candidates().some((item: any) => item.field === 'bnl_union_level' && item.to === 1)).toBe(false);
    f.q.psc_ideology = 'Anticapitalism, Unilateralism';
    expect(f.candidates().some((item: any) => item.field === 'bnl_union_level' && item.to === 1)).toBe(true);
  });

  it.each([
    [0, 85, true], [1, 59, true], [1, 60, false], [1, 85, false],
    [2, 20, false], [3, 20, false],
  ])('gates Madrid diplomacy at roadmap %i and momentum %i: %s', (roadmap, momentum, allowed) => {
    const f = setup({ foreign_minister_party: 'ciu', ciu_roadmap: roadmap,
      independence_movement: momentum, cat_spa_relations: 20, art155_ever: false });
    expect(f.candidates().some(item => item.kind === 'diplomacy')).toBe(allowed);
  });

  it('offers a broad existing policy catalogue with capped ordinary service transitions', () => {
    const f = setup({ cat_coalition: ['icv'], ...Object.fromEntries(offices.map(field => [field, 'icv'])),
      healthcare_spending: 2, education_spending: 2, social_spending_cap: 3, generalitat_surplus: 0,
      icv_ideology: 'Green Left, Plurinationalism', parlament_lgbt_passed: true });
    expect(new Set(f.candidates().map((item: any) => item.field)).size).toBeGreaterThan(10);
    expect(f.candidates().some((item: any) => ['education_spending', 'healthcare_spending'].includes(item.field) && item.to === 3)).toBe(false);
    expect(f.candidates().some((item: any) => item.to === 'segregation')).toBe(true);
  });
});

describe('NPC initiative responses and enactment', () => {
  it('credits the real separate PSC ballot in an entirely NPC government', () => {
    const f = setup({ cat_coalition: ['psc'], ...Object.fromEntries(offices.map(field => [field, 'psc'])),
      psc_ideology: 'Social Democracy, Federalism', psc_split: true,
      congreso_parties_catalunya: ['psc', 'psoe'], congreso_constituencies: ['catalunya'],
      psc_congreso_catalunya_support: 25, psoe_congreso_catalunya_support: 0, abstain_congreso_catalunya_support: 25 });
    const playerBefore = f.q.erc_parlament_barcelona_young_support;
    propose(f, 'healthcare_spending', 0);
    answer(f, 'accept');
    expect(f.q.psc_congreso_catalunya_support).toBeGreaterThan(25);
    expect(f.q.psoe_congreso_catalunya_support).toBe(0);
    expect(f.q.erc_parlament_barcelona_young_support).toBe(playerBefore);
  });
  it('accepts an actual cut, applies the policy modifiers and costs no executive resources', () => {
    const f = setup();
    due(f);
    answer(f, 'accept');
    expect(f.q.healthcare_spending).toBe(-2);
    expect(f.q.active_mods.healthcare_copaid.active).toBe(true);
    expect(f.q.government_budget).toBe(7);
    expect(f.q.party_resources).toBe(4);
    expect(f.q.burdens_broken).toBe(true);
  });

  it('protest halves only the player’s direct losses while keeping policy effects and NPC losses', () => {
    const raw = setup();
    due(raw);
    answer(raw, 'accept');
    const protested = setup();
    due(protested);
    answer(protested, 'protest');
    expect(protested.q.healthcare_spending).toBe(raw.q.healthcare_spending);
    expect(protested.q.active_mods.healthcare_copaid.def.targets).toEqual(raw.q.active_mods.healthcare_copaid.def.targets);
    expect(20 - protested.q.erc_parlament_barcelona_young_support).toBeCloseTo((20 - raw.q.erc_parlament_barcelona_young_support) / 2);
    expect(protested.q.ciu_parlament_barcelona_young_support).toBeCloseTo(raw.q.ciu_parlament_barcelona_young_support);
    expect(protested.q.ciu_relations).toBe(55);
    expect(protested.q.coalition_rupture_recheck).toBe(true);
  });

  // Normal charges 1 from 55 relations; Hard keeps 2 until 65.
  it.each([[0, 55, 1], [0, 64, 1], [0, 80, 1], [1, 55, 2], [1, 64, 2], [1, 65, 1], [1, 80, 1]])(
    'stopping at difficulty %i and %i relations costs %i resources', (difficulty, relations, cost) => {
    const f = setup({ difficulty, ciu_relations: relations });
    due(f);
    answer(f, 'stop');
    expect(f.q.healthcare_spending).toBe(-1);
    expect(f.q.party_resources).toBe(4 - cost);
    expect(f.q.government_budget).toBe(7);
    expect(f.q.government_does_things_timer).toBeGreaterThanOrEqual(8);
    f.adapter.goToScene(`${scene}.stop`);
    expect(f.q.party_resources).toBe(4 - cost);
  });

  it.each([{ ciu_relations: 54 }, { party_resources: 0 }, { difficulty: 1, party_resources: 1 }, { cat_coalition: ['ciu'], cat_coalition_support: [], ciu_relations: 80 }])(
    'guards disabled stop responses at resolution: %j', overrides => {
      const f = setup(overrides);
      due(f);
      const frame = f.adapter.goToScene(scene);
      expect(frame.choices.find(c => c.id.endsWith('.stop'))?.canChoose).toBe(false);
      const before = f.q.party_resources;
      f.adapter.goToScene(`${scene}.stop`);
      expect(f.q.party_resources).toBe(before);
      expect(f.q.healthcare_spending).toBe(-1);
    });

  it('allows formal external support to stop an action but excludes abstention', () => {
    const f = setup({ cat_coalition: ['ciu'], cat_coalition_support: ['erc'] });
    due(f);
    answer(f, 'stop');
    const abstain = setup({ cat_coalition: ['ciu'], cat_coalition_abstain: ['erc'] });
    due(abstain);
    abstain.adapter.goToScene(scene);
    expect(abstain.q.npc_government_can_stop).toBe(false);
  });

  it('redirects a compatible NPC’s cut into a real budget proposal without enacting taxes early', () => {
    const f = setup({ cat_coalition: ['psc', 'erc'], president_party: 'psc', economy_minister_party: 'psc',
      health_minister_party: 'psc', psc_ideology: 'Centrist Social Democracy, Federalism', psc_relations: 60,
      generalitat_surplus: -2.5, budget_year: 2012, budget_year_attempted: 2012, tax_policy_level: 0 });
    propose(f, 'healthcare_spending', -2);
    answer(f, 'alternative');
    expect(f.q.healthcare_spending).toBe(-1);
    expect(f.q.tax_policy_level).toBe(0);
    expect(f.q.budget_draft.tax_policy_level).toBe(1);
    expect(f.q.budget_draft_origin.proposer_party).toBe('psc');
    expect(f.q.government_budget).toBe(7);
    const frame = f.adapter.goToScene(`${scene}.resolve`);
    // Repeated resolution cannot submit or enact a second initiative.
    expect(f.q.tax_policy_level).toBe(0);
    expect(frame.html).toBeDefined();
  });

  it('rechecks an agreement or lost ministry before charging or enacting', () => {
    for (const change of ['agreement', 'authority']) {
      const f = setup();
      due(f);
      f.adapter.goToScene(scene);
      if (change === 'agreement') f.q.coalition_policy_commitments = [{ kind: 'healthcare_spending', target: -1, status: 'applied' }];
      else f.q.health_minister_party = 'erc';
      f.adapter.goToScene(`${scene}.protest`);
      expect(f.q.healthcare_spending).toBe(-1);
      expect(f.q.ciu_relations).toBe(60);
      expect(f.q.npc_government_initiative).toBeNull();
    }
  });

  it('enacts agricultural diversification through the shared setter', () => {
    const f = setup({ cat_coalition: ['icv'], ...Object.fromEntries(offices.map(field => [field, 'icv'])) });
    propose(f, 'territory_livestock', -1);
    answer(f, 'accept');
    expect(f.q.territory_livestock).toBe(-1);
    expect(f.q.active_mods.territory_livestock.def.targets.welfare_index_growth).toBe(0.6);
  });

  it('preserves the ATC baseline and requires the real LGBTI prerequisite', () => {
    const f = setup({ cat_coalition: ['cdc'], ...Object.fromEntries(offices.map(field => [field, 'cdc'])),
      parlament_current_ciu: 'cdc', cdc_ideology: 'Centre-right Liberalism, Pragmatic Independence',
      independence_movement: 80, independence_trust: 70 });
    propose(f, 'economy_atc_level', 1);
    answer(f, 'accept');
    (gameLib as any).engineTick(f.q);
    propose(f, 'economy_atc_level', 2);
    answer(f, 'accept');
    expect(f.q.active_mods.economy_atc1.hidden).toBe(true);
    expect(f.q.active_mods.economy_atc1.ticks_active).toBe(1);
    expect(f.q.independence_trust).toBeGreaterThan(60);
    f.q.cdc_ideology = 'Social Democracy, Independence';
    f.q.healthcare_sexual_level = 1;
    expect(f.candidates().some((item: any) => item.field === 'healthcare_sexual_level')).toBe(false);
    f.q.parlament_lgbt_passed = true;
    expect(f.candidates().some((item: any) => item.field === 'healthcare_sexual_level' && item.to === 2)).toBe(true);
  });

  it('keeps only the realized current tourism package when policy returns to neutral', () => {
    const f = setup({ cat_coalition: ['icv'], ...Object.fromEntries(offices.map(field => [field, 'icv'])),
      icv_ideology: 'Green Left, Plurinationalism', bnl_tourism_level: 0 });
    const initial = f.q.icv_parlament_barcelona_young_support;
    propose(f, 'bnl_tourism_level', -1);
    answer(f, 'accept');
    expect(f.q.bnl_tourism_electoral_routes.length).toBeGreaterThan(0);
    f.q.icv_ideology = 'Centre-right Liberalism, Plurinationalism';
    propose(f, 'bnl_tourism_level', 0);
    answer(f, 'accept');
    expect(f.q.icv_parlament_barcelona_young_support).toBeCloseTo(initial);
    expect(f.q.bnl_tourism_electoral_routes).toEqual([]);
  });

  it('revises the curriculum without restarting its ramp and records the current electoral package', () => {
    const f = setup({ cat_coalition: ['icv'], ...Object.fromEntries(offices.map(field => [field, 'icv'])),
      icv_ideology: 'Green Left, Plurinationalism', education_spending: 1 });
    propose(f, 'education_policy_main', 'democratic');
    answer(f, 'accept');
    for (let i = 0; i < 3; i++) (gameLib as any).engineTick(f.q);
    f.q.education_policy_next_revision_month = 0;
    propose(f, 'education_policy_main', 'language');
    answer(f, 'accept');
    expect(f.q.active_mods.education_school_policy.ticks_active).toBe(3);
    expect(f.q.active_mods.education_school_policy.def.electoral_transfers.length).toBeGreaterThan(0);
    expect(f.q.education_policy_secondary).toBe('humanities');
  });

  it('carries protest into a passed NPC tax budget and leaves other parties’ losses unchanged', () => {
    function pass(response: string) {
      const f = setup({ cat_coalition: ['psc', 'erc'], president_party: 'psc', economy_minister_party: 'psc',
        health_minister_party: 'psc', psc_ideology: 'Social Democracy, Federalism', psc_relations: 60,
        generalitat_surplus: -0.5, budget_year: 2012, budget_year_attempted: 2012, tax_policy_level: 0 });
      for (const party of f.q.parties) f.q[`${party}_parlament_s`] = 0;
      Object.assign(f.q, { psc_parlament_s: 70, erc_parlament_s: 30, ppc_parlament_s: 35 });
      propose(f, 'tax_policy_level', 1);
      answer(f, response);
      const result = f.adapter.engine.getCurrentChoices()!;
      f.adapter.choose(result.findIndex((c: any) => c.id.endsWith('.review_budget')));
      f.adapter.goToScene('parlament_budget.vote_yes');
      expect(f.q.parlament_budget_can_pass).toBe(true);
      f.adapter.goToScene('parlament_budget.pass');
      expect(f.errors.mock.calls.filter(call => String(call[0]).includes('action'))).toEqual([]);
      expect(f.q.tax_policy_level).toBe(1);
      expect(f.errors.mock.calls.filter(call => String(call[0]).includes('action'))).toEqual([]);
      return f.q;
    }
    const raw = pass('accept');
    const protested = pass('protest');
    expect(20 - protested.erc_parlament_barcelona_middle_support).toBeCloseTo((20 - raw.erc_parlament_barcelona_middle_support) / 2);
    expect(protested.psc_parlament_barcelona_middle_support).toBeCloseTo(raw.psc_parlament_barcelona_middle_support);
  });
});

describe('NPC initiative framing for the player', () => {
  function choiceTitle(frame: { choices: { id: string; title: string }[] }, name: string) {
    return frame.choices.find(c => c.id === `${scene}.${name}`)?.title;
  }

  it('welcomes an initiative serving the player’s voters without removing protest or persuasion', () => {
    const f = setup({ vicepresident_party: 'ciu', vp_digital_level: 0 });
    const frame = propose(f, 'vp_digital_level', 1);
    expect(f.q.npc_government_welcome).toBe(true);
    expect(choiceTitle(frame, 'accept')).toBe('A welcome initiative!');
    expect(choiceTitle(frame, 'protest')).toBeDefined();
    expect(choiceTitle(frame, 'stop')).toBeDefined();
    const burdens = f.q.burdens_done;
    answer(f, 'accept');
    expect(f.q.vp_digital_level).toBe(1);
    // The shared classification still credits governing burdens on enactment.
    expect(f.q.burdens_done).toBe(burdens + 1);
  });

  it('keeps the reluctant wording for a cut', () => {
    const f = setup();
    const frame = propose(f, 'healthcare_spending', -2);
    expect(f.q.npc_government_welcome).toBe(false);
    expect(choiceTitle(frame, 'accept')).toBe('We can\'t but accept this new development');
  });

  it('only mentions our alternative when the tax budget came from it', () => {
    const fixture = { cat_coalition: ['psc', 'erc'], president_party: 'psc', economy_minister_party: 'psc',
      health_minister_party: 'psc', psc_ideology: 'Centrist Social Democracy, Federalism', psc_relations: 60,
      generalitat_surplus: -2.5, budget_year: 2012, budget_year_attempted: 2012, tax_policy_level: 0 };
    const accepted = setup(fixture);
    propose(accepted, 'tax_policy_level', 1);
    answer(accepted, 'accept');
    expect(accepted.q.npc_government_outcome).toContain('has submitted a regional-tax proposal');
    expect(accepted.q.npc_government_outcome).not.toContain('alternative');
    vi.restoreAllMocks();
    const redirected = setup(fixture);
    propose(redirected, 'healthcare_spending', -2);
    answer(redirected, 'alternative');
    expect(redirected.q.npc_government_outcome).toContain('Following our alternative proposal');
  });
});
