import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { gameLib } from '../src/game-bindings';
import { bindSceneRuntime } from './helpers/scene-runtime';

// A general election in Catalonia is its own contest: Catalan Congreso turnout
// settles toward a target (base + Spain-wide polarisation), PSC and
// the Podemos list mobilise better, independence voters stay home more often,
// and borrowed votes no longer trades with abstention.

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

const CAT = 'catalunya';
const parties = (q: Q, c: string) => [...q['congreso_parties_' + c], 'abstain'];
const sup = (q: Q, p: string, c: string) => q[`${p}_congreso_${c}_support`] || 0;
const distance = (a: Q, b: Q, c: string) =>
  parties(a, c).reduce((sum, p) => sum + Math.abs(sup(a, p, c) - sup(b, p, c)), 0);
const abs = (q: Q) => sup(q, 'abstain', CAT);
const psoeC = (q: Q) => (q.psc_split ? 'psc' : 'psoe');
const valid = (q: Q) => q.congreso_parties_catalunya.filter((p: string) => sup(q, p, CAT) > 0);

// Moves n points into Catalan abstention pro rata from every valid party
// (negative n: out of abstention, pro rata into the parties).
function toAbstention(q: Q, n: number) {
  const list = valid(q);
  const total = list.reduce((s: number, p: string) => s + sup(q, p, CAT), 0);
  for (const p of list) q[`${p}_congreso_${CAT}_support`] -= (n * sup(q, p, CAT)) / total;
  q[`abstain_congreso_${CAT}_support`] += n;
}

describe('Catalan Congreso turnout target', () => {
  it('pulls raised Catalan Congreso abstention back toward the target', () => {
    const a = opening();
    const b = clone(a);
    toAbstention(b, 5);
    tick(a);
    tick(b);
    const gap = abs(b) - abs(a);
    // The rule closes 12% of the gap a month: 5 × 0.88 ≈ 4.4.
    expect(gap).toBeGreaterThan(4.25);
    expect(gap).toBeLessThan(4.55);
    tick(a, 35);
    tick(b, 35);
    expect(abs(b) - abs(a)).toBeLessThan(1);
  });

  it('pushes lowered abstention back up', () => {
    const a = opening();
    const b = clone(a);
    toAbstention(b, -5);
    tick(a);
    tick(b);
    const gap = abs(b) - abs(a);
    expect(gap).toBeGreaterThan(-4.55);
    expect(gap).toBeLessThan(-4.25);
  });

  it('ignores an upcoming Spanish election: turnout is the same on election day', () => {
    const a = opening();
    const b = clone(a);
    b.next_spanish_election_time = b.time + 2;
    tick(a);
    tick(b);
    for (const c of a.congreso_constituencies) expect(distance(a, b, c), c).toBeLessThan(1e-9);
  });

  it('mobilises when Vox is strong in the rest of Spain', () => {
    const a = opening();
    const b = clone(a);
    b.pp_congreso_rest_support -= 8;
    b.vox_congreso_rest_support = (b.vox_congreso_rest_support || 0) + 8;
    tick(a);
    tick(b);
    expect(abs(a) - abs(b)).toBeGreaterThan(0.1);
  });

  it('returning voters favour PSC over ERC', () => {
    const a = opening();
    const b = clone(a);
    toAbstention(b, 5);
    const psc = psoeC(a);
    const before = Object.fromEntries([psc, 'erc'].map(p => [p, sup(b, p, CAT) - sup(a, p, CAT)]));
    tick(a);
    tick(b);
    const rel = (p: string) => (sup(b, p, CAT) - sup(a, p, CAT) - before[p]) / sup(a, p, CAT);
    expect(rel(psc)).toBeGreaterThan(0);
    expect(rel(psc) / rel('erc')).toBeGreaterThan(1.5);
  });

  it('borrowed votes leaves Catalan abstention to the turnout rule', () => {
    const a = opening();
    const b = clone(a);
    const psc = psoeC(b);
    b[`${psc}_congreso_${CAT}_support`] -= 3;
    b[`erc_congreso_${CAT}_support`] += 3;
    tick(a);
    tick(b);
    expect(Math.abs(abs(b) - abs(a))).toBeLessThan(0.01);
  });
});
