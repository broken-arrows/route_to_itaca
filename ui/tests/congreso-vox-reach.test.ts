import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { DendryAdapter } from '../src/engine/adapter';

// Vox's emergence and its January 2019 surge drain the right everywhere, but
// Vox reaches less of it where the right votes for a regional party or for the
// PP as its regional party (Euskadi, Galicia, Catalunya); there the rest of the
// drain stays home. In Navarra the surge draws on UPN while it runs apart.

const game = readFileSync('../out/game.json', 'utf8');
const REGIONS = ['rest', 'catalunya', 'euskadi', 'galicia', 'navarra'];

function start(overrides: Record<string, unknown>) {
  const compiled = JSON.parse(game);
  compiled.scenes['post_event.events_choice'].options = [];
  compiled.scenes['post_event.elections_choice'].options = [];
  const adapter = DendryAdapter.fromJSONText(JSON.stringify(compiled));
  adapter.beginGame([1, 2, 3, 4]);
  adapter.goToScene('root.start');
  const q = adapter.qualities as any;
  Object.assign(q, { player_party: 'erc', year: 2019, month: 1, month_actions: 0, month_actions_last: 0, rubicon: false,
    cat_spa_relations: 5, spanish_pm_party: 'psoe', upn_in_pp: false, vox_active: true, ...overrides });
  // The same right-wing stocks everywhere, so only the constituency differs.
  for (const c of REGIONS) {
    Object.assign(q, { [`pp_congreso_${c}_support`]: 20, [`cs_congreso_${c}_support`]: 10, [`vox_congreso_${c}_support`]: 0.5 });
    if (c === 'navarra') q.upn_congreso_navarra_support = 20;
  }
  return { adapter, q };
}

const sup = (q: any, p: string, c: string) => Number(q[`${p}_congreso_${c}_support`] || 0);
function change(q: any, run: () => void) {
  const parties = ['pp', 'cs', 'vox', 'upn', 'abstain'];
  const before = Object.fromEntries(REGIONS.map(c => [c, Object.fromEntries(parties.map(p => [p, sup(q, p, c)]))]));
  run();
  return Object.fromEntries(REGIONS.map(c => [c, Object.fromEntries(parties.map(p => [p, sup(q, p, c) - before[c][p]]))]));
}

describe('Vox regional reach', () => {
  it('January surge: smaller Vox gains in Euskadi, Galicia and Catalunya; the rest stays home', () => {
    const { adapter, q } = start({ hidden_vox_surge: false });
    const d = change(q, () => adapter.goToScene('post_event'));
    expect(q.hidden_vox_surge).toBe(true);
    expect(d.rest.vox).toBeGreaterThan(1);
    for (const c of ['catalunya', 'euskadi', 'galicia']) {
      expect(d[c].vox, c).toBeGreaterThan(0);
      expect(d[c].vox, c).toBeLessThan(0.6 * d.rest.vox);
      // The right loses about as many voters there; the unreached part abstains.
      expect(-d[c].pp, c).toBeGreaterThan(0.7 * -d.rest.pp);
    }
    expect(d.euskadi.vox).toBeLessThan(d.catalunya.vox);
    // Navarra's surge comes from UPN while it runs apart from the PP.
    expect(d.navarra.upn).toBeLessThan(0);
    expect(d.navarra.vox).toBeGreaterThan(1);
  });

  it('emergence: PP-proportional drain with the same regional reach', () => {
    const { adapter, q } = start({ vox_active: false });
    const d = change(q, () => adapter.goToScene('vox_emergence'));
    expect(q.vox_active).toBe(true);
    for (const c of ['catalunya', 'euskadi', 'galicia']) {
      expect(d[c].vox, c).toBeGreaterThan(0);
      expect(d[c].vox, c).toBeLessThan(0.6 * d.rest.vox);
      expect(d[c].pp + d[c].vox + d[c].abstain, c).toBeCloseTo(0, 10);
      expect(d[c].abstain, c).toBeGreaterThan(0);
    }
    expect(d.rest.abstain).toBeCloseTo(0, 10);
    expect(d.rest.pp + d.rest.vox).toBeCloseTo(0, 10);
    expect(d.navarra.vox).toBe(0);
  });
});
