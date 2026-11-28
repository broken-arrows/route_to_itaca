import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { gameLib } from '../src/game-bindings';
import { bindSceneRuntime } from './helpers/scene-runtime';

// Spain's Congreso macro is the Catalan series minus 80% of its
// Catalan-specific part, so a Generalitat-only change reaches the rest of
// Spain damped, while Catalunya and Spanish-government changes pass through.
// The cat_spa step returns voters when relations improve.

const game = JSON.parse(readFileSync(resolve(__dirname, '../../out/game.json'), 'utf8'));

type Q = Record<string, any>;

function quiet<T>(run: () => T): T {
  const prevLog = console.log;
  const prevInfo = console.info;
  console.log = () => {};
  console.info = () => {};
  try {
    return run();
  } finally {
    console.log = prevLog;
    console.info = prevInfo;
  }
}

function opening(): Q {
  const prevWindow = (globalThis as any).window;
  (globalThis as any).window = { location: { protocol: 'http:', hostname: '127.0.0.1', href: 'http://127.0.0.1/' } };
  try {
    return quiet(() => {
      const runtime = bindSceneRuntime({} as Q);
      const q = runtime.Q;
      for (const id of ['root.start_menu', 'root.start']) {
        for (const blk of game.scenes[id].onArrival) {
          new Function('state', 'Q', 'G', blk.$code).call(
            { achieve() {}, game, _compileChoices: () => null },
            runtime.state,
            q,
            runtime.G,
          );
        }
      }
      Object.assign(q, { year: 2012, month: 8, time: 1, game_random_seed: 7, game_random_state: 7 });
      // Clones must be plain data (the adapter qualities are a Proxy).
      const s = JSON.parse(JSON.stringify(q));
      // One month in, the Spanish gaps exist, so later table changes act
      // mid-game rather than being part of their steady-state start.
      tick(s);
      return s;
    });
  } finally {
    (globalThis as any).window = prevWindow;
  }
}

const clone = (q: Q): Q => JSON.parse(JSON.stringify(q));

function tick(q: Q, months = 1) {
  quiet(() => {
    for (let m = 0; m < months; m++) {
      q.time++;
      q.month++;
      if (q.month > 12) {
        q.month = 1;
        q.year++;
      }
      (gameLib as any).engineTick(q);
    }
  });
}

const parties = (q: Q, c: string) => [...q['congreso_parties_' + c], 'abstain'];
const sup = (q: Q, p: string, c: string) => q[`${p}_congreso_${c}_support`] || 0;
// Total support moved between two otherwise identical games.
const distance = (a: Q, b: Q, c: string) =>
  parties(a, c).reduce((sum, p) => sum + Math.abs(sup(a, p, c) - sup(b, p, c)), 0);
// The colour tables are engine constants: a game moves one through
// Q.engine_table_overrides, every leader key set to the same level.
const GEN_KEYS = ['CiU', 'CDC_ERC', 'ART155', 'JxCat', 'PSC', 'Comuns', 'ERC', 'CUP', 'Cs', 'player'];
const GOB_KEYS = ['PP_min', 'PSOE_min', 'Podemos', 'Cs'];
const COLOUR_TABLES = ['GEN_GDP_ABS', 'GOB_GDP_ABS', 'GEN_DISSENT_MOD', 'GOB_DISSENT_MOD', 'WELFARE_LEVEL_BY_GEN'];
const shift = (q: Q, table: string, level: number) => {
  const keys = table.startsWith('GOB_') ? GOB_KEYS : GEN_KEYS;
  q.engine_table_overrides = { ...q.engine_table_overrides, [table]: Object.fromEntries(keys.map(k => [k, level])) };
};

const regions = (q: Q) => q.congreso_constituencies.filter((c: string) => c !== 'catalunya');

// Three otherwise identical games (colour tables pinned to 0), 24 months after
// one table changes in two of them.
function compare(change: (generalitat: Q, gobierno: Q) => void) {
  const base = opening();
  const generalitat = clone(base);
  const gobierno = clone(base);
  for (const q of [base, generalitat, gobierno]) for (const table of COLOUR_TABLES) shift(q, table, 0);
  change(generalitat, gobierno);
  tick(base, 24);
  tick(generalitat, 24);
  tick(gobierno, 24);
  return { base, generalitat, gobierno };
}

function expectDampedOutsideCatalunya({ base, generalitat, gobierno }: ReturnType<typeof compare>, max: number) {
  // Both changes move the Catalan series identically, so Catalunya responds identically.
  expect(distance(base, generalitat, 'catalunya')).toBeGreaterThan(0.3);
  expect(distance(base, generalitat, 'catalunya')).toBeCloseTo(distance(base, gobierno, 'catalunya'), 10);
  for (const c of regions(base)) {
    const ratio = distance(base, generalitat, c) / distance(base, gobierno, c);
    expect(ratio, c).toBeGreaterThan(0.03);
    expect(ratio, c).toBeLessThan(max);
  }
  // Damped, not inverted.
  const pp = (q: Q) => sup(q, 'pp', 'rest') - sup(base, 'pp', 'rest');
  expect(Math.sign(pp(generalitat))).toBe(Math.sign(pp(gobierno)));
  expect(pp(gobierno)).not.toBe(0);
}

const spanish = (q: Q, key: string, offset: string) => q[key] + (q[offset] || 0);
const independence = (q: Q) => {
  const parties: string[] = q.congreso_parties_catalunya;
  const indy = ['erc', 'ciu', 'cdc', 'dl', 'jxcat', 'jxsi', 'pdcat', 'junts', 'cup', 'fr'];
  const valid = parties.reduce((sum, p) => sum + sup(q, p, 'catalunya'), 0);
  return parties.filter(p => indy.includes(p)).reduce((sum, p) => sum + sup(q, p, 'catalunya'), 0) / valid * 100;
};

describe('Congreso Spanish macro', () => {
  it('damps a Generalitat-only GDP change outside Catalunya, while a Gobierno one passes through', () => {
    const run = compare((generalitat, gobierno) => {
      shift(generalitat, 'GEN_GDP_ABS', 1);
      shift(gobierno, 'GOB_GDP_ABS', 1);
    });
    expectDampedOutsideCatalunya(run, 0.3);
    // Spain's offset removes 80% of the Generalitat term and none of the Gobierno one.
    expect(run.gobierno.spa_gdp_offset).toBe(run.base.spa_gdp_offset);
    expect(run.generalitat.spa_gdp_offset - run.base.spa_gdp_offset).toBeCloseTo(-0.8, 2);
  });

  it('damps a Generalitat-only dissent change outside Catalunya, while a Gobierno one passes through', () => {
    expectDampedOutsideCatalunya(
      compare((generalitat, gobierno) => {
        shift(generalitat, 'GEN_DISSENT_MOD', 5);
        shift(gobierno, 'GOB_DISSENT_MOD', 5);
      }),
      0.3,
    );
  });

  it('keeps 20% of the Generalitat welfare colour level in the Spanish welfare series', () => {
    const { base, generalitat } = compare(generalitat => shift(generalitat, 'WELFARE_LEVEL_BY_GEN', 5));
    const catalan = generalitat.welfare_index - base.welfare_index;
    const spain = spanish(generalitat, 'welfare_index', 'spa_welfare_offset') - spanish(base, 'welfare_index', 'spa_welfare_offset');
    expect(catalan).toBeGreaterThan(1);
    expect(spain / catalan).toBeCloseTo(0.2, 2);
  });

  it('passes the Catalan conflict terms to Spain in full', () => {
    const base = opening();
    const conflict = clone(base);
    conflict.cat_spa_relations += 30; // better relations lift Catalan GDP
    tick(base, 12);
    tick(conflict, 12);
    expect(conflict.gdp_growth).toBeGreaterThan(base.gdp_growth + 0.2);
    expect(conflict.spa_gdp_offset).toBe(base.spa_gdp_offset);
  });

  it('gives Madrid its own welfare policy in the Spanish series', () => {
    const pp = opening();
    const psoe = clone(pp);
    psoe.spanish_coalition = ['psoe'];
    tick(pp, 24);
    tick(psoe, 24);
    const catalan = psoe.welfare_index - pp.welfare_index;
    const spain = spanish(psoe, 'welfare_index', 'spa_welfare_offset') - spanish(pp, 'welfare_index', 'spa_welfare_offset');
    // Half of Madrid's level reaches Catalonia too; Spain gets all of it.
    expect(catalan).toBeGreaterThan(0.5);
    expect(spain).toBeGreaterThan(catalan * 1.5);
  });

  it('pulls the Catalunya Congreso independence vote toward its Parlament share', () => {
    const base = opening();
    const lent = clone(base);
    // Half of the Congreso independence vote goes to PSC, as if lent away.
    for (const p of ['ciu', 'erc']) {
      const moved = sup(lent, p, 'catalunya') / 2;
      lent[`${p}_congreso_catalunya_support`] -= moved;
      lent.psoe_congreso_catalunya_support += moved;
    }
    const gap = () => independence(base) - independence(lent);
    const before = gap();
    tick(base, 24);
    tick(lent, 24);
    expect(before).toBeGreaterThan(5);
    expect(gap()).toBeLessThan(0.7 * before);
    for (const c of regions(base)) expect(distance(base, lent, c), c).toBe(0);
  });

  it('returns the cat_spa transfers when relations recover', () => {
    const before = opening();
    const worse = clone(before);
    worse._prev_spa_cat_spa += 10; // relations fall 10 more points this month
    tick(before);
    tick(worse);
    const change = (p: string, c: string) => sup(worse, p, c) - sup(before, p, c);
    expect(change('pp', 'rest')).toBeGreaterThan(0);
    expect(change('psoe', 'rest')).toBeLessThan(0);
    expect(change('erc', 'catalunya')).toBeGreaterThan(0);
    expect(change('ciu', 'catalunya')).toBeGreaterThan(0);
    expect(change('psoe', 'catalunya')).toBeLessThan(0);
    const moved = Object.fromEntries(before.congreso_constituencies.map((c: string) => [c, distance(before, worse, c)]));
    expect(moved.navarra).toBe(0);

    worse._prev_spa_cat_spa -= 10; // and recover them the next month
    tick(before);
    tick(worse);
    for (const c of before.congreso_constituencies) {
      if (c === 'navarra') continue;
      expect(moved[c], c).toBeGreaterThan(0.1);
      // Catalunya's borrowed-vote relaxation acts on the displaced month too.
      expect(distance(before, worse, c), c).toBeLessThan((c === 'catalunya' ? 0.05 : 0.02) * moved[c]);
    }
  });

  it('does not ratchet voters when relations bounce at the floor', () => {
    const steady = opening();
    const bouncing = clone(steady);
    const checked = ['catalunya', 'rest', 'galicia', 'valencia'];
    let firstFall: Record<string, number> = {};
    for (let month = 0; month < 24; month++) {
      bouncing._prev_spa_cat_spa += month % 2 ? -1 : 1;
      tick(steady);
      tick(bouncing);
      if (month === 0) firstFall = Object.fromEntries(checked.map(c => [c, distance(steady, bouncing, c)]));
    }
    // A one-way channel would have moved about 12 falls' worth by now. In
    // Catalunya the borrowed-vote relaxation also sheds ~3% of each excursion.
    for (const c of checked) {
      expect(firstFall[c], c).toBeGreaterThan(0.01);
      expect(distance(steady, bouncing, c), c).toBeLessThan((c === 'catalunya' ? 0.5 : 0.1) * firstFall[c]);
    }
  });
});
