import { describe, expect, it } from 'vitest';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { runNoActionLocalSimulation, runNoActionSimulation } from './support/no-action-monte-carlo';

const GAME = path.join(__dirname, '..', '..', 'out', 'game.json');

describe('no-action Monte Carlo runner', () => {
  it.skipIf(!existsSync(GAME))('advances only through pass-time and records one post-2012 election', () => {
    const result = runNoActionSimulation({
      gamePath: GAME,
      seed: 12092012,
      difficulty: 'normal',
    });
    expect(result.baseline.year).toBe(2012);
    expect(result.final.year).toBeGreaterThan(2012);
    expect(result.monthsAdvanced).toBeGreaterThanOrEqual(12);
    expect(result.targetElectionKeys).toEqual([`${result.final.year}-${result.final.month}`]);
    // Stop at the first election even if it precedes the historical interventions.
    // The separate formation test below exercises the JxSi route.
    expect(Number.isFinite(result.seatDelta)).toBe(true);
    expect(Number.isFinite(result.final.validVoteShare.cs)).toBe(true);
    expect(result.baseline.families.abstention).toBeGreaterThan(0);
    expect(result.final.families).toHaveProperty('sovereignty_joint_lists');
    expect(result.final.families).toHaveProperty('ciu_successors_outside_joint_lists');
    expect(result.final.families).not.toHaveProperty('icr');
    expect(result.final.families).not.toHaveProperty('erc');
    expect(result.final.support.ppc).toBeGreaterThanOrEqual(0);
  }, 30_000);

  it.skipIf(!existsSync(GAME))('can execute the ERC JxSi formation path headlessly', () => {
    const results = [12092012, 12092013, 12092014, 12092015].map((seed) =>
      runNoActionSimulation({ gamePath: GAME, seed, difficulty: 'normal' }));
    const formed = results.find((result) => result.structuralState.jxsiFormed);
    expect(formed).toBeDefined();
    expect(formed!.final.support.jxsi).toBeGreaterThan(0);
    expect(formed!.final.validVoteShare.jxsi).toBeGreaterThan(0);
  }, 30_000);

  // The seeded policy decides list formations. Seed 12092014 now accepts the
  // March 2015 JxCat list, which is a temporary game ending, so it never
  // reaches the locals. This seed takes the plebiscitary election instead.
  // Opt-in (NO_ACTION_LOCALS=1): seed 12092015 now also accepts the JxCat list.
  it.skipIf(!existsSync(GAME) || !process.env.NO_ACTION_LOCALS)('continues past an early Parlament election to the May 2015 locals', () => {
    const result = runNoActionLocalSimulation({
      gamePath: GAME,
      seed: 12092015,
      difficulty: 'normal',
    });
    expect(result.historicalStructuralEvents).toContain('plebiscite_election');
    expect(result.result.year).toBe(2015);
    expect(result.result.month).toBe(5);
    expect(result.result.totalBarcelonaSeats).toBe(41);
    expect(Object.keys(result.result.redBeltWinners)).toHaveLength(20);
  }, 30_000);
});
