import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';

const require = createRequire(import.meta.url);
(globalThis as any).jQuery = vi.fn();
const BrowserUserInterface = require('../../vendor/dendrynexus-ten/lib/ui/browser.js') as {
  prototype: Record<string, any>;
};
const gameJs = readFileSync(resolve(import.meta.dirname, '../../out/html/game.js'), 'utf8');
const KEY = 'dnt:a513a6fa-16c8-4cdf-a385-0e359a976a66:settings-old';

// A freshly constructed old-shell UI, as after a browser refresh: engine
// constructor defaults, nothing read from storage yet.
function freshUi() {
  const ui = Object.create(BrowserUserInterface.prototype);
  Object.assign(ui, {
    settings_key: KEY,
    disable_bg: false,
    animate: false,
    animate_bg: true,
    disable_audio: false,
    show_portraits: true,
    game: {},
    setTextFormatter: vi.fn(),
    dendryEngine: { setGameLib: vi.fn(), state: { qualities: {} } },
  });
  return ui;
}

// Runs the old shell's real boot order: game.js main() via dendryModifyUI,
// then window.onload (which loads settings before mounting widgets).
async function boot() {
  const ui = freshUi();
  (window as any).dendryUI = ui;
  new Function(gameJs)();
  (window as any).dendryModifyUI(ui);
  (globalThis as any).mountWidgets = vi.fn();
  (window as any).syncTabLocks = vi.fn();
  try {
    await (window as any).onload();
  } catch {
    // Widget/tooltip wiring after loadSettings needs a full DOM; irrelevant here.
  }
  return ui;
}

describe('old-shell settings across a page reload', () => {
  afterEach(() => {
    localStorage.clear();
    document.body.className = '';
  });

  it('keeps every stored display option instead of resetting it on boot', async () => {
    localStorage.setItem(KEY, JSON.stringify({
      animate: false,
      disableBg: true,
      animateBg: false,
      showPortraits: false,
      disableAudio: true,
      darkMode: true,
    }));

    const ui = await boot();

    expect(ui.animate).toBe(false);
    expect(ui.disable_bg).toBe(true);
    expect(ui.animate_bg).toBe(false);
    expect(ui.show_portraits).toBe(false);
    expect(ui.dark_mode).toBe(true);
    expect(document.body.classList.contains('dark-mode')).toBe(true);
    expect(JSON.parse(localStorage.getItem(KEY)!)).toMatchObject({
      animate: false,
      disableBg: true,
      showPortraits: false,
      darkMode: true,
    });
  });

  it('starts a first-time player with animations and portraits on, light mode', async () => {
    const ui = await boot();

    expect(ui.animate).toBe(true);
    expect(ui.show_portraits).toBe(true);
    expect(ui.dark_mode).toBe(false);
    expect(ui.disable_bg).toBe(false);
  });
});
