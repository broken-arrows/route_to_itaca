import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import { bindSceneRuntime } from './helpers/scene-runtime';

const scene = readFileSync(resolve(import.meta.dirname, '../../source/scenes/party_paths/cup/cup_leadership.scene.dry'), 'utf8');
const pointsSection = scene.slice(scene.search(/^@points\r?$/m));
const code = pointsSection.match(/on-arrival:\s*\{!([\s\S]*?)!\}/)![1];

function points(overrides: Record<string, unknown>) {
  // Neutral roadmap, list and candidate inputs: only the trust term differs.
  const q: Record<string, any> = {
    parlament_current_ciu: 'cdc', cdc_roadmap: 1, erc_roadmap: 1, cdc_leader: 'Carles Puigdemont',
    cup_in_jxsi: false, cup_in_jxcat: false, ...overrides,
  };
  const runtime = bindSceneRuntime(q, { random: vi.fn(() => 0.5) });
  vi.spyOn(console, 'log').mockImplementation(() => {});
  new Function('Q', 'G', code).call({}, runtime.Q, runtime.G);
  vi.restoreAllMocks();
  // Roadmaps give PL +2 and the candidate PL +1; staying outside a joint list gives Endavant +1.
  return { pl: q.cup_poble_lliure_points - 3, en: q.cup_endavant_points - 1 };
}

describe('CUP leadership trust term', () => {
  it.each([
    [55, { pl: 1, en: 0 }], [60, { pl: 2, en: 0 }],
    [45, { pl: 0, en: 0 }], [35, { pl: 0, en: 1 }], [15, { pl: 0, en: 3 }],
  ])('scores in-office trust %s', (trust, expected) => {
    expect(points({ independence_trust_regime: 'indy', independence_trust: trust })).toEqual(expected);
  });

  it('reads the opposition-era reserve while trust is pinned out of office', () => {
    expect(points({ independence_trust_regime: 'out', independence_trust: 0, independence_trust_reserve: 52 }))
      .toEqual({ pl: 1, en: 0 });
    expect(points({ independence_trust_regime: 'out', independence_trust: 0, independence_trust_reserve: 28 }))
      .toEqual({ pl: 0, en: 2 });
  });
});
