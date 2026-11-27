import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DendryAdapter } from '../src/engine/adapter';

// gdp_impulse: a law's temporary growth effect, alive only while its money
// settles (its fiscal window), mirrored for one window when it is repealed.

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
  Object.assign(q, { year: 2016, month: 3, week: 1, roadmap_year: 2019, rubicon: 0, ...overrides });
  const lib = adapter.engine.gameLib;
  const tick = (n = 1) => { for (let i = 0; i < n; i++) lib.engineTick(q); };
  return { adapter, q, lib, tick };
}
const PROBE = { id: 'probe', fiscal_ticks: 12, targets: { generalitat_surplus: 0.02, gdp_impulse: -0.2 } };
const impulse = (q: Record<string, any>, id = 'probe') => q.active_mods[id].live_effect.gdp_impulse;

describe('gdp_impulse during the fiscal window', () => {
  it('applies only during the fiscal window', () => {
    const { q, lib, tick } = setup();
    lib.registerLaw(q, PROBE);
    for (let t = 1; t <= 12; t++) {
      tick();
      expect(impulse(q), `tick ${t}`).toBeCloseTo(-0.2, 10);
    }
    tick();
    expect(impulse(q)).toBe(0);
  });

  it('ramps like the fiscal settlement', () => {
    const { q, lib, tick } = setup();
    lib.registerLaw(q, { ...PROBE, ramp_ticks: 4 });
    tick(2);
    expect(impulse(q)).toBeCloseTo(-0.1, 10);
  });

  it('is ignored without fiscal_ticks', () => {
    const { q, lib, tick } = setup();
    lib.registerLaw(q, { id: 'probe', targets: { gdp_impulse: -0.2 } });
    tick();
    expect(impulse(q) ?? 0).toBe(0);
  });

  it('feeds the GDP target and is damped in Spain', () => {
    // Same state and random stream twice; only the law differs.
    const { q, lib, tick } = setup();
    const snapshot = structuredClone({ ...q });
    tick();
    const base = { gdp: q.gdp_growth, spa: q.spa_gdp_offset };
    for (const key of Object.keys(q)) delete q[key];
    Object.assign(q, structuredClone(snapshot));
    lib.registerLaw(q, PROBE);
    tick();
    expect(q.gdp_growth - base.gdp).toBeCloseTo(0.28 * -0.2, 6);
    expect(q.spa_gdp_offset - base.spa).toBeCloseTo(0.28 * (-0.8 * -0.2), 6);
  });
});

describe('gdp_impulse repeal reversal', () => {
  it('mirrors the settled share on repeal', () => {
    const { q, lib, tick } = setup();
    lib.registerLaw(q, PROBE);
    tick(6);
    lib.deactivateLaw(q, 'probe');
    const entry = q.active_mods.probe;
    expect(entry.gdp_reversal.value).toBeCloseTo(0.1, 10);
    expect(entry.gdp_reversal.ticks_left).toBe(12);
    for (let t = 1; t <= 12; t++) {
      tick();
      expect(impulse(q), `tick ${t}`).toBeCloseTo(0.1, 10);
    }
    tick();
    expect(entry.gdp_reversal).toBeUndefined();
    expect(impulse(q)).toBe(0);
  });

  it('has no reversal before settlement', () => {
    const { q, lib } = setup();
    lib.registerLaw(q, PROBE);
    lib.deactivateLaw(q, 'probe');
    expect(q.active_mods.probe.gdp_reversal).toBeUndefined();
  });

  it('mirrors fully after full settlement', () => {
    const { q, lib, tick } = setup();
    lib.registerLaw(q, PROBE);
    tick(12);
    lib.deactivateLaw(q, 'probe');
    expect(q.active_mods.probe.gdp_reversal.value).toBeCloseTo(0.2, 10);
  });

  it('sizes a ramped 24-tick law by its ramped total', () => {
    const { q, lib, tick } = setup();
    lib.registerLaw(q, { id: 'probe', fiscal_ticks: 24, ramp_ticks: 6, targets: { generalitat_surplus: 0.02, gdp_impulse: -0.1 } });
    tick(24);
    lib.deactivateLaw(q, 'probe');
    expect(q.active_mods.probe.gdp_reversal.value).toBeCloseTo((0.1 * 21.5) / 24, 10);
  });

  it('never produces NaN without a surplus target', () => {
    const { q, lib, tick } = setup();
    lib.registerLaw(q, { id: 'probe', fiscal_ticks: 12, targets: { gdp_impulse: -0.2 } });
    tick(3);
    lib.deactivateLaw(q, 'probe');
    expect(q.active_mods.probe.gdp_reversal).toBeUndefined();
    tick();
    expect(Number.isFinite(q.gdp_growth)).toBe(true);
  });

  it('handles an old-save entry without fiscal_applied', () => {
    const { q, lib, tick } = setup();
    lib.registerLaw(q, PROBE);
    delete q.active_mods.probe.fiscal_applied;
    lib.deactivateLaw(q, 'probe');
    expect(q.active_mods.probe.gdp_reversal).toBeUndefined();
    tick();
    expect(Number.isFinite(q.gdp_growth)).toBe(true);
  });

  it('keeps a pending reversal through cut, restore, cut', () => {
    const { q, lib, tick } = setup();
    lib.registerLaw(q, PROBE);
    tick(12);
    lib.deactivateLaw(q, 'probe');
    tick(3);
    lib.registerLaw(q, PROBE);
    expect(q.active_mods.probe.gdp_reversal.value).toBeCloseTo(0.2, 10);
    expect(q.active_mods.probe.gdp_reversal.ticks_left).toBe(9);
    tick();
    expect(impulse(q)).toBeCloseTo(0, 10);
  });

  it('counts down once per calendar month in Rubicon', () => {
    const { q, lib, tick } = setup();
    lib.registerLaw(q, PROBE);
    tick(12);
    q.rubicon = 1;
    q.month = 4;
    lib.deactivateLaw(q, 'probe');
    const reversal = () => q.active_mods.probe.gdp_reversal;
    tick();
    expect(reversal().ticks_left).toBe(11);
    tick(3);
    expect(reversal().ticks_left).toBe(11);
    q.month = 5;
    tick();
    expect(reversal().ticks_left).toBe(10);
  });

  it('nets to zero over cut, restore, cut, restore', () => {
    const { q, lib, tick } = setup();
    let total = 0;
    const run = (n: number) => { for (let i = 0; i < n; i++) { tick(); total += impulse(q); } };
    lib.registerLaw(q, PROBE);
    run(12);
    lib.deactivateLaw(q, 'probe');
    run(11);
    lib.registerLaw(q, PROBE);
    run(1);
    lib.deactivateLaw(q, 'probe');
    run(14);
    expect(q.active_mods.probe.gdp_reversal).toBeUndefined();
    expect(total).toBeCloseTo(0, 6);
  });

  it('nets to zero for a ramped law repealed mid-window', () => {
    const { q, lib, tick } = setup();
    let total = 0;
    lib.registerLaw(q, { id: 'probe', fiscal_ticks: 24, ramp_ticks: 6, targets: { generalitat_surplus: 0.02, gdp_impulse: -0.1 } });
    for (let i = 0; i < 10; i++) { tick(); total += impulse(q); }
    lib.deactivateLaw(q, 'probe');
    for (let i = 0; i < 26; i++) { tick(); total += impulse(q); }
    expect(total).toBeCloseTo(0, 6);
  });

  it('counts a sunset reversal from its own month', () => {
    const { q, lib, tick } = setup();
    lib.registerLaw(q, { ...PROBE, expires: { year: 2016, month: 4 } });
    tick(12);
    q.month = 4;
    tick();
    expect(q.active_mods.probe.active).toBe(false);
    expect(q.active_mods.probe.gdp_reversal.ticks_left).toBe(11);
    expect(impulse(q)).toBeCloseTo(0.2, 10);
  });
});

// Ladder impulses (settled total x k: services/pay .8, taxes .4); ruling variants second.
const LADDER_IMPULSE: Record<string, [number | undefined, number?]> = {
  education_cuts: [-0.19], education_ppp: [-0.24], education_privatized: [-0.96, -0.77],
  education_expansion: [0.19], education_modernization: [0.24], education_public: [0.53, 0.53],
  healthcare_cuts: [-0.24], healthcare_copaid: [-0.29], healthcare_privatized: [-1.15, -0.96],
  healthcare_expansion: [0.24], healthcare_dental: [0.29], healthcare_public: [0.62, 0.58],
  public_salary_cuts: [-0.19], public_salary_deep_cuts: [-0.24],
  public_salary_improvement: [0.19], public_salary_expansion: [0.24],
  regional_taxes_very_low: [0.19], regional_taxes_low: [0.1], regional_taxes_moderate: [undefined],
  regional_taxes_high: [-0.1], regional_taxes_very_high: [-0.19],
};
const RULINGS = ['education_public_ruling', 'education_privatized_ruling', 'healthcare_public_ruling', 'healthcare_privatized_ruling'];

describe('policy ladder impulses', () => {
  it('carry sized impulses and no permanent gdp_growth', () => {
    const { adapter, q } = setup();
    const ladders: [string, number[]][] = [
      ['education_spending', [-3, -2, -1, 1, 2, 3]], ['healthcare_spending', [-3, -2, -1, 1, 2, 3]],
      ['public_salary_level', [-2, -1, 1, 2]], ['tax_policy_level', [-2, -1, 0, 1, 2]],
    ];
    for (const ruling of [false, true]) {
      for (const key of RULINGS) q[key] = ruling;
      for (const [field, levels] of ladders) {
        for (const level of levels) {
          Object.assign(q, { education_spending: 0, healthcare_spending: 0, public_salary_level: 0, tax_policy_level: 0 });
          adapter.goToScene('generalitat_setpolicy');
          q[field] = level;
          adapter.goToScene('generalitat_setpolicy');
          for (const [id, values] of Object.entries(LADDER_IMPULSE)) {
            const entry = q.active_mods[id];
            if (!entry?.active) continue;
            const label = `${field} ${level} ruling ${ruling}: ${id}`;
            expect(entry.def.targets.gdp_growth, label).toBeUndefined();
            const expected = ruling && values.length > 1 ? values[1] : values[0];
            if (expected === undefined) expect(entry.def.targets.gdp_impulse, label).toBeUndefined();
            else expect(entry.def.targets.gdp_impulse, label).toBeCloseTo(expected, 10);
          }
        }
      }
    }
  });

  it('gives opening laws only their unpaid window', () => {
    const { q, tick } = setup();
    expect(q.active_mods.education_cuts.ticks_active).toBe(9);
    tick(3);
    expect(impulse(q, 'education_cuts')).toBeCloseTo(-0.19, 10);
    expect(impulse(q, 'healthcare_cuts')).toBeCloseTo(-0.24, 10);
    tick();
    expect(impulse(q, 'education_cuts')).toBe(0);
    tick(8);
    expect(impulse(q, 'regional_taxes_high')).toBeCloseTo(-0.1, 10);
    tick();
    expect(impulse(q, 'regional_taxes_high')).toBe(0);
  });

  it('nets the extra saving when education goes from -2 to -3', () => {
    const { adapter, q, tick } = setup();
    q.education_spending = -2;
    adapter.goToScene('generalitat_setpolicy');
    tick(12);
    q.education_spending = -3;
    q.education_privatized_ruling = false;
    adapter.goToScene('generalitat_setpolicy');
    tick();
    const total = ['education_cuts', 'education_ppp', 'education_privatized']
      .reduce((sum, id) => sum + (impulse(q, id) || 0), 0);
    expect(total).toBeCloseTo(-0.96 + 0.19 + 0.24, 6);
  });
});

// Static guard over every scene: an impulse only lives inside a fiscal window.
describe('gdp_impulse authoring', () => {
  const sceneRoot = resolve(import.meta.dirname, '../../source/scenes');
  const calls: { file: string; text: string }[] = [];
  const walk = (dir: string) => {
    for (const name of readdirSync(dir)) {
      const path = join(dir, name);
      if (statSync(path).isDirectory()) walk(path);
      else if (name.endsWith('.dry')) {
        const source = readFileSync(path, 'utf8');
        for (let at = source.indexOf('registerLaw('); at >= 0; at = source.indexOf('registerLaw(', at + 1)) {
          let depth = 0, end = at + 'registerLaw'.length;
          for (; end < source.length; end++) {
            if (source[end] === '(') depth++;
            else if (source[end] === ')' && --depth === 0) break;
          }
          calls.push({ file: name, text: source.slice(at, end + 1) });
        }
      }
    }
  };
  walk(sceneRoot);

  it('gives every gdp_impulse law a fiscal window', () => {
    const impulses = calls.filter((call) => call.text.includes('gdp_impulse'));
    expect(impulses.length).toBeGreaterThan(40);
    for (const call of impulses) expect(call.text, call.file).toMatch(/fiscal_ticks\s*:\s*\d+/);
  });

  it('keeps no permanent gdp_growth on converted taxes and general cuts', () => {
    for (const id of ['bank_deposit_tax', 'nonproductive_corporate_assets_tax', 'inheritance_tax_strong',
      'inheritance_tax_partial', 'environmental_emissions_levies', 'nuclear_production_tax', 'general_cuts_']) {
      const call = calls.find((c) => c.text.includes(`id:"${id}`));
      expect(call, id).toBeDefined();
      expect(call!.text, id).not.toMatch(/gdp_growth/);
      expect(call!.text, id).toMatch(/gdp_impulse/);
    }
  });
});
