import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { gameLib } from '../src/game-bindings';
import { bindSceneRuntime } from './helpers/scene-runtime';

// Podemos channeling relaxes, at a modest monthly rate, toward a target set by
// the level of Spanish dissent (Catalan dissent + spa_dissent_offset): high
// discontent keeps it near 1, a calm Spain lets it fade to a floor (Podemos
// keeps a core it channels), and it stays in 0..1.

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

function opening(channeling: number): Q {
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
      Object.assign(q, { year: 2014, month: 6, time: 23, game_random_seed: 7, game_random_state: 7 });
      Object.assign(q, { podemos_surged: true, podemos_channeling: channeling });
      // Clones must be plain data (the adapter qualities are a Proxy).
      return JSON.parse(JSON.stringify(q));
    });
  } finally {
    (globalThis as any).window = prevWindow;
  }
}

const clone = (q: Q): Q => JSON.parse(JSON.stringify(q));

function tick(q: Q) {
  quiet(() => {
    q.time++;
    q.month++;
    if (q.month > 12) {
      q.month = 1;
      q.year++;
    }
    (gameLib as any).engineTick(q);
  });
}

// Holds Spanish dissent near `spanish` by resetting the Catalan series each month.
function hold(q: Q, spanish: number, months: number) {
  const path: number[] = [];
  for (let m = 0; m < months; m++) {
    q.social_dissent = spanish - (q.spa_dissent_offset || 0);
    tick(q);
    path.push(q.podemos_channeling);
  }
  return path;
}

describe('Podemos channeling', () => {
  it('rises with the level of Spanish dissent', () => {
    const levels = [20, 35, 45, 60, 80].map(spanish => {
      const q = opening(0.5);
      hold(q, spanish, 1);
      return q.podemos_channeling;
    });
    for (let i = 1; i < levels.length; i++) expect(levels[i]).toBeGreaterThan(levels[i - 1]);
    expect(levels[0]).toBeLessThan(0.5);
    expect(levels.at(-1)).toBeGreaterThan(0.5);
  });

  it('reads Spanish dissent, not Catalan dissent alone', () => {
    const calm = opening(0.5);
    const angry = clone(calm);
    angry.spa_dissent_offset = (calm.spa_dissent_offset || 0) + 15;
    tick(calm);
    tick(angry);
    expect(calm.social_dissent).toBeCloseTo(angry.social_dissent, 10);
    expect(angry.podemos_channeling).toBeGreaterThan(calm.podemos_channeling);
  });

  it('relaxes gradually toward its target and settles there', () => {
    const fading = hold(opening(1), 25, 60);
    const rising = hold(opening(0.1), 70, 60);
    // A modest monthly rate, not a jump to the target.
    expect(1 - fading[0]).toBeGreaterThan(0.005);
    expect(1 - fading[0]).toBeLessThan(0.1);
    expect(rising[0] - 0.1).toBeLessThan(0.1);
    // Monotone approach while far from the target (monthly dissent noise
    // makes it jitter once it gets there).
    for (let m = 1; m < 24; m++) {
      expect(fading[m]).toBeLessThanOrEqual(fading[m - 1]);
      expect(rising[m]).toBeGreaterThanOrEqual(rising[m - 1]);
    }
    expect(fading.at(-1)).toBeLessThan(0.45);
    expect(rising.at(-1)).toBeGreaterThan(0.85);
    // Settled: the last year barely moves.
    expect(Math.abs(fading.at(-1)! - fading.at(-13)!)).toBeLessThan(0.05);
    expect(Math.abs(rising.at(-1)! - rising.at(-13)!)).toBeLessThan(0.05);
  });

  it('recovers a one-off loss when discontent persists', () => {
    const steady = opening(0.8);
    hold(steady, 55, 24);
    const hit = clone(steady);
    hit.podemos_channeling -= 0.12; // as a repeat election does
    const gap = () => steady.podemos_channeling - hit.podemos_channeling;
    hold(steady, 55, 24);
    hold(hit, 55, 24);
    expect(gap()).toBeGreaterThan(0);
    expect(gap()).toBeLessThan(0.12 / 2);
  });

  it('stays within 0..1 at extreme dissent', () => {
    for (const channeling of hold(opening(1), 100, 24)) expect(channeling).toBeLessThanOrEqual(1);
    for (const channeling of hold(opening(0), 0, 24)) expect(channeling).toBeGreaterThanOrEqual(0);
  });

  it('fades to a floor, not to zero, in a calm Spain', () => {
    const calm = hold(opening(1), 0, 120);
    const floor = calm.at(-1)!;
    expect(floor).toBeGreaterThan(0.15);
    expect(floor).toBeLessThan(0.45);
    // Settled at the floor: the last two years barely move.
    expect(Math.abs(floor - calm.at(-25)!)).toBeLessThan(0.02);
    // A small loss below the floor is recovered even without discontent.
    const hit = opening(floor - 0.12);
    hold(hit, 0, 36);
    expect(hit.podemos_channeling).toBeGreaterThan(floor - 0.03);
  });

  it('does not move before Podemos surges', () => {
    const q = opening(0.4);
    q.podemos_surged = false;
    hold(q, 80, 3);
    expect(q.podemos_channeling).toBe(0.4);
  });
});
