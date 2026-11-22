import { beforeAll, describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { gameLib } from '../src/game-bindings';
import { DendryAdapter } from '../src/engine/adapter';

let fixture: Record<string, any>;
beforeAll(() => {
  const adapter = DendryAdapter.fromJSONText(
    readFileSync(path.resolve(__dirname, '../../out/game.json'), 'utf8'),
  );
  adapter.beginGame([1, 2, 3, 4]);
  adapter.goToScene('root.start');
  adapter.goToScene('root.normal_mode');
  adapter.goToScene('root.esquerra');
  let frame = adapter.goToScene('root.esquerra_2');
  for (let guard = 0; frame.effectiveRole !== 'desk' && guard < 20; guard++) {
    const choice = frame.choices.findIndex(choice => choice.canChoose);
    if (choice < 0) throw new Error(`Introduction dead-ended at ${frame.sceneId}`);
    frame = adapter.choose(choice);
  }
  expect(frame.effectiveRole).toBe('desk');
  adapter.goToScene('election_simulation.2012_11');
  fixture = JSON.parse(JSON.stringify(adapter.qualities));
  Object.assign(fixture, {
    year: 2012, month: 11, week: 1, time: 4,
    next_election_year: 2015, next_election_month: 9,
    next_election_week: 1, next_election_time: 38,
  });
});
function tick(q: Record<string, any>) {
  q.parlament_vote_trace_enabled = true;
  q.parlament_vote_trace = { ticks: 0, mechanisms: {} };
  gameLib.engineTick(q);
}
function ready() {
  const q = JSON.parse(JSON.stringify(fixture));
  // A single real cell keeps its matrix coefficient independent of changing
  // national population weights. All macro inputs still come from the game.
  q.parlament_constituencies = ['girona'];
  q.parlament_demographics = ['rural'];
  tick(q);
  return q;
}
function coefficient(q: Record<string, any>, signal: string) {
  const c = JSON.parse(JSON.stringify(q));
  const previous = c[signal];
  tick(c);
  return c.parlament_vote_trace.mechanisms[`matrix.${signal}`].abs / (c[signal] - previous);
}
describe('Parlament political signal observation', () => {
  it.each([
    ['Carme Forcadell', 'girona', 'rural', 'independence_movement', -6, 1.30, false],
    ['Carme Forcadell', 'barcelona', 'middle', 'independence_movement', 6, 1.12, false],
    ['Pere Aragonès', 'tarragona', 'ind', 'independence_movement', 6, 0.85, false],
    ['Raül Romeva', 'barcelona', 'middle', 'independence_trust', 6, 1.20, false],
    ['Raül Romeva', 'barcelona', 'middle', 'independence_trust', 6, 1.25, true],
  ])('applies %s’s matrix response in %s/%s', (leader, province, demographic, signal, change, scale, shared) => {
    const baseline = structuredClone(fixture);
    baseline.parlament_constituencies = [province];
    baseline.parlament_demographics = [demographic];
    gameLib.initRandom(baseline, 173);
    gameLib.resetParlamentSignalBaseline(baseline);
    baseline[signal] += change;
    if (shared) {
      const suffix = `_parlament_${province}_${demographic}_support`;
      // Give CUP positive matrix demand so the shared list competes for donors.
      baseline.independence_movement += 8;
      baseline.erc_in_jxsi = true;
      for (const party of baseline.parties) baseline[`${party}${suffix}`] = 0;
      baseline[`jxsi${suffix}`] = 25;
      baseline[`cup${suffix}`] = 20;
      baseline[`psc${suffix}`] = 15;
      baseline[`abstain${suffix}`] = 40;
    }
    const changed = structuredClone(baseline);
    changed.erc_leader = leader;
    baseline.erc_leader = 'Oriol Junqueras';
    tick(baseline);
    tick(changed);
    const trace = `matrix.${signal}`;
    const original = baseline.parlament_vote_trace.mechanisms[trace];
    const adjusted = changed.parlament_vote_trace.mechanisms[trace];
    expect(Math.abs(original.il)).toBeGreaterThan(.01);
    expect(adjusted.il).toBeCloseTo(original.il * scale, 10);
    expect(adjusted.icr).toBe(original.icr);
    if (shared) {
      expect(changed.erc_parlament_barcelona_middle_support).toBe(0);
      expect(changed.jxsi_parlament_barcelona_middle_support).toBeGreaterThan(baseline.jxsi_parlament_barcelona_middle_support);
    }
  });

  it.each([
    ['tarragona', 'unemployed', -0.018],
    ['girona', 'unemployed', 0],
    ['tarragona', 'middle', 0],
  ])('limits Rovira’s unemployment response in %s/%s', (province, demographic, coefficient) => {
    const q = ready();
    q.parlament_constituencies = [province];
    q.parlament_demographics = [demographic];
    q.erc_leader = 'Marta Rovira';
    const unemployment = q.unemployment;
    tick(q);
    const change = q.parlament_vote_trace.mechanisms['matrix.unemployment']?.il ?? 0;
    expect(change).toBeCloseTo(coefficient * (q.unemployment - unemployment), 10);
  });

  it('uses the opening national valid-vote share to damp monthly external mobilization', () => {
    const q = ready();
    for (const p of q.parties) q[`${p}_parlament_girona_rural_support`] = 0;
    Object.assign(q, {
      erc_parlament_girona_rural_support: 40,
      psc_parlament_girona_rural_support: 40,
      abstain_parlament_girona_rural_support: 20,
      independence_movement: 95, cat_spa_relations: 0,
    });
    delete q.parlament_participation;
    tick(q);
    const traces = q.parlament_vote_trace.mechanisms;
    const requested = traces['requested.nonlinear.participation_mobilization'].il;
    expect(requested).toBeGreaterThan(0);
    expect(traces['nonlinear.participation_mobilization'].il).toBeCloseTo(requested * 0.5, 10);
  });
  it.each([40, 10])('reinforces active-movement CUP disappointment while preserving recovery (previous trust %s)', previousTrust => {
    const q = ready();
    q.independence_movement = 95;
    q.independence_trust = 20;
    q.parlament_signal_baseline.independence_trust = previousTrust;
    const profile = gameLib.getParlamentDisappointmentProfile(q);
    tick(q);
    const change = q.independence_trust - previousTrust;
    const depth = (30 - q.independence_trust) / 30;
    const oldResponse = -.025 * change * depth * .6 * 1.2;
    const route = q.parlament_vote_trace.mechanisms['requested.nonlinear.cup_trust'];
    expect(route.cup).toBeCloseTo(oldResponse * (0.06 / 0.025) * (change < 0 ? profile.cupFactor : 1), 10);
    expect(Math.sign(route.cup)).toBe(-Math.sign(change));
    expect(route.cup + route.icr + route.il).toBeCloseTo(0, 10);
  });

  it('separates accumulated FNC disappointment from socioeconomic feeding without bypassing formation', () => {
    const q = ready();
    q.independence_movement = 95;
    q.independence_trust = 20;
    q.fnc_formed = true;
    q.pxc_dissolved = true;
    const dormant = structuredClone(q);
    dormant.fnc_formed = false;
    tick(q);
    tick(dormant);
    const dissent = Math.min(1, Math.max(0, (q.social_dissent - 40) / 32));
    const route = q.parlament_vote_trace.mechanisms['requested.nonlinear.fnc_feeding'];
    expect(route.fnc).toBeCloseTo(.03 * .35 * dissent * gameLib.fncReach(q, 'girona', 'rural'), 10);
    expect(q.parlament_vote_trace.mechanisms['requested.nonlinear.fnc_accumulated_disappointment'].fnc).toBeGreaterThan(0);
    expect(Object.values(route).reduce((sum: number, value) => sum + Number(value), 0)).toBeCloseTo(0, 10);
    expect(dormant.parlament_vote_trace.mechanisms['requested.nonlinear.fnc_feeding']).toBeUndefined();
    expect(dormant.parlament_vote_trace.mechanisms['requested.nonlinear.fnc_accumulated_disappointment']).toBeUndefined();
  });

  it.each(['independence_movement', 'independence_trust'])('counts between-tick %s after serialization, exactly once', signal => {
    let q = ready();
    const factor = coefficient(q, signal);
    const previous = q[signal];
    q[signal] += 5;
    q = JSON.parse(JSON.stringify(q));
    tick(q);
    expect(q.parlament_vote_trace.mechanisms[`matrix.${signal}`].abs).toBeCloseTo(factor * (q[signal] - previous), 9);
    const nextPrevious = q[signal];
    tick(q);
    expect(q.parlament_vote_trace.mechanisms[`matrix.${signal}`].abs).toBeCloseTo(factor * (q[signal] - nextPrevious), 9);
  });

  it('preserves direct vote transfers and still counts the same event\'s momentum change', () => {
    const q = ready();
    const previous = q.independence_movement;
    const factor = coefficient(q, 'independence_movement');
    const ercBefore = q.erc_parlament_girona_rural_support;
    gameLib.applyParlamentTransfers(q, 'girona', 'rural', {}, [
      { mechanism: 'event.rally', from: 'abs', to: 'il', amount: 1 },
    ]);
    expect(q.erc_parlament_girona_rural_support).toBeCloseTo(ercBefore + 1);
    q.independence_movement += 5;
    tick(q);
    expect(q.parlament_vote_trace.mechanisms['matrix.independence_movement'].abs)
      .toBeCloseTo(factor * (q.independence_movement - previous), 9);
  });

  it('starts old saves and replacement electorate fixtures from their current signals', () => {
    const q = ready();
    delete q.parlament_signal_baseline;
    q.independence_movement += 8;
    const previous = q.independence_movement;
    const factor = coefficient(q, 'independence_movement');
    tick(q);
    expect(q.parlament_vote_trace.mechanisms['matrix.independence_movement'].abs)
      .toBeCloseTo(factor * (q.independence_movement - previous), 9);
    q.independence_movement -= 12;
    gameLib.resetParlamentSignalBaseline(q);
    const resetPrevious = q.independence_movement;
    tick(q);
    expect(q.parlament_vote_trace.mechanisms['matrix.independence_movement'].abs)
      .toBeCloseTo(factor * (q.independence_movement - resetPrevious), 9);
  });
});
