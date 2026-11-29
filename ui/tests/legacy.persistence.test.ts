import { createRequire } from 'node:module';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const require = createRequire(import.meta.url);
(globalThis as any).jQuery = vi.fn();

const BrowserUserInterface = require(
  'dendrynexus-ten/lib/ui/browser.js',
) as {
  prototype: Record<string, any>;
  canonicalSlot(slot: string | number): string;
};
const { createSaveStore } = require(
  'dendrynexus-ten/lib/persistence.js',
) as {
  createSaveStore(options: Record<string, unknown>): any;
};

function makeUi(gameVersion = '0.1.0') {
  const ui = Object.create(BrowserUserInterface.prototype);
  ui.max_slots = 8;
  ui.DateOptions = {};
  ui.saveStore = createSaveStore({
    storage: localStorage,
    ifid: 'a513a6fa-16c8-4cdf-a385-0e359a976a66',
    gameVersion,
    now: () => new Date('2026-08-11T12:00:00.000Z'),
  });
  ui.dendryEngine = {
    state: { sceneId: 'parlament_digital.vote_result' },
    getExportableState: vi.fn(() => ({ sceneId: 'parlament_digital.vote_result', qualities: {} })),
    setState: vi.fn(),
  };
  ui.hideSaveSlots = vi.fn();
  ui.populateSaveSlots = vi.fn();
  return ui;
}

describe('old-shell persistence adapter', () => {
  it('loads an edited save with achievements disabled and explains the restriction', () => {
    const ui = makeUi();
    ui.saveSlot(0);
    const key = 'dnt:a513a6fa-16c8-4cdf-a385-0e359a976a66:save:manual-1';
    const record = JSON.parse(ui.saveStore.export('manual-1').data);
    record.state.qualities.resources = 999;
    localStorage.setItem(key, JSON.stringify(record));
    ui.loadSlot(0);
    expect(ui.dendryEngine.setState).toHaveBeenCalledWith(expect.objectContaining({
      achievementsEligible: false, qualities: { resources: 999 },
    }));
    expect(window.alert).toHaveBeenCalledWith(expect.stringMatching(/achievements disabled/i));
  });

  beforeEach(() => {
    localStorage.clear();
    vi.restoreAllMocks();
    vi.spyOn(window, 'alert').mockImplementation(() => undefined);
    vi.spyOn(window, 'confirm').mockReturnValue(true);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it('derives its save and settings keys from the compiled IFID', () => {
    const ui = Object.create(BrowserUserInterface.prototype);
    ui.game = { info: { ifid: 'GAME-A', version: '1.0.0' } };
    ui._configurePersistence();

    expect(ui.settings_key).toBe('dnt:game-a:settings-old');
    ui.saveStore.write('manual-1', { sceneId: 'root' });
    expect(localStorage.getItem('dnt:game-a:save:manual-1')).not.toBeNull();
  });

  it('keeps zero-based DOM ids behind one-based canonical slots', () => {
    expect(BrowserUserInterface.canonicalSlot('a0')).toBe('auto-1');
    expect(BrowserUserInterface.canonicalSlot('a1')).toBe('auto-2');
    expect(BrowserUserInterface.canonicalSlot(0)).toBe('manual-1');
    expect(BrowserUserInterface.canonicalSlot(7)).toBe('manual-8');
  });

  it('writes the shared envelope and unwraps state before loading', () => {
    const ui = makeUi();
    ui.saveSlot(0);

    const envelope = JSON.parse(ui.saveStore.export('manual-1').data);
    expect(envelope).toMatchObject({
      saveFormatVersion: 1,
      gameVersion: '0.1.0',
      meta: {
        savedAt: '2026-08-11T12:00:00.000Z',
        sceneId: 'parlament_digital.vote_result',
      },
    });

    ui.loadSlot(0);
    expect(ui.dendryEngine.setState).toHaveBeenCalledWith(envelope.state);
  });

  it('keeps the manual save loadable if the permission request rejects', async () => {
    const ui = makeUi();
    const persist = vi.fn().mockRejectedValue(new DOMException('Unavailable', 'SecurityError'));
    vi.stubGlobal('navigator', { storage: { persist } });

    ui.saveSlot(0);
    expect(persist).toHaveBeenCalledOnce();
    await Promise.resolve();
    ui.loadSlot(0);
    expect(ui.dendryEngine.setState).toHaveBeenCalledOnce();

    makeUi().saveSlot(1);
    expect(persist).toHaveBeenCalledOnce();
  });

  it('rotates the newest autosave to auto-2 without changing its envelope', () => {
    const ui = makeUi();
    ui.dendryEngine.getExportableState
      .mockReturnValueOnce({ sceneId: 'first' })
      .mockReturnValueOnce({ sceneId: 'second' });
    ui.dendryEngine.state.sceneId = 'first';
    ui.autosave();
    const firstEnvelope = ui.saveStore.export('auto-1').data;

    ui.dendryEngine.state.sceneId = 'second';
    ui.autosave();

    expect(ui.saveStore.export('auto-2').data).toBe(firstEnvelope);
    expect(JSON.parse(ui.saveStore.export('auto-1').data).state.sceneId).toBe('second');
  });

  it.each(['manual save', 'autosave rotation'])('offers an importable snapshot of the current game if a %s write fails', async (action) => {
    const ui = makeUi();
    ui.recoverySaveFilename = 'route-to-itaca.dnt';
    const persist = vi.fn().mockResolvedValue(true);
    vi.stubGlobal('navigator', { storage: { persist } });
    const showMessage = vi.fn<(message: string, download: () => void) => void>();
    vi.stubGlobal('showClassicMessage', showMessage);
    const createObjectURL = vi.fn<(file: Blob) => string>().mockReturnValue('blob:test');
    vi.stubGlobal('URL', { createObjectURL, revokeObjectURL: vi.fn() });
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined);
    const state = { sceneId: 'current', qualities: { resources: 7 }, achievementsEligible: true };
    if (action === 'autosave rotation') ui.saveStore.write('auto-1', { sceneId: 'older' });
    ui.dendryEngine.state = state;
    ui.dendryEngine.getExportableState.mockReturnValue(state);
    const setItem = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new DOMException('Exceeded the quota.', 'QuotaExceededError');
    });
    if (action === 'autosave rotation') ui.autosave();
    else ui.saveSlot(3);

    expect(showMessage).toHaveBeenCalledWith(expect.stringContaining('Exceeded the quota.'), expect.any(Function));
    expect(persist).not.toHaveBeenCalled();
    expect(click).not.toHaveBeenCalled();
    expect(localStorage.getItem('dnt:a513a6fa-16c8-4cdf-a385-0e359a976a66:save:manual-4')).toBeNull();

    vi.useFakeTimers({ toFake: ['setTimeout'] });
    showMessage.mock.calls[0][1]();
    expect(click).toHaveBeenCalledOnce();
    expect(click.mock.contexts[0]).toHaveProperty('download', 'route-to-itaca.dnt');
    const data = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(reader.error);
      reader.readAsText(createObjectURL.mock.calls[0][0]);
    });
    vi.runAllTimers();
    setItem.mockRestore();
    expect(ui.saveStore.import('manual-4', data).ok).toBe(true);
    expect(ui.saveStore.read('manual-4').record).toMatchObject({
      meta: { sceneId: 'current' },
      state,
    });
  });

  it('requires confirmation for an incompatible game version', () => {
    const ui = makeUi('0.2.0');
    localStorage.setItem('dnt:a513a6fa-16c8-4cdf-a385-0e359a976a66:save:manual-1', JSON.stringify({
      saveFormatVersion: 1,
      gameVersion: '0.3.0',
      meta: { savedAt: '2026-08-11T12:00:00.000Z', sceneId: 'older' },
      state: { sceneId: 'older' },
    }));
    vi.mocked(window.confirm).mockReturnValue(false);

    ui.loadSlot(0);
    expect(ui.dendryEngine.setState).not.toHaveBeenCalled();

    vi.mocked(window.confirm).mockReturnValue(true);
    ui.loadSlot(0);
    expect(ui.dendryEngine.setState).toHaveBeenCalledWith({ sceneId: 'older', achievementsEligible: false });
  });

  it('renders corrupt saves as occupied, deletable, and exportable', () => {
    const ui = makeUi();
    ui.populateSaveSlots = BrowserUserInterface.prototype.populateSaveSlots;
    localStorage.setItem('dnt:a513a6fa-16c8-4cdf-a385-0e359a976a66:save:auto-1', '{bad json');
    document.body.innerHTML = `
      <span id="save_info_a0"></span>
      <button id="save_button_a0"></button>
      <button id="delete_button_a0"></button>
      <button id="export_button_a0"></button>
    `;

    ui.populateSaveSlots(0, 1);

    expect(document.getElementById('save_info_a0')!.textContent).toBe('Corrupt save');
    expect((document.getElementById('save_button_a0') as HTMLButtonElement).disabled).toBe(true);
    expect((document.getElementById('delete_button_a0') as HTMLButtonElement).disabled).toBe(false);
    expect((document.getElementById('export_button_a0') as HTMLButtonElement).disabled).toBe(false);
  });

  it('stores all old-shell settings in the canonical settings-old record', () => {
    const ui = makeUi();
    Object.assign(ui, {
      settings_key: 'dnt:a513a6fa-16c8-4cdf-a385-0e359a976a66:settings-old',
      animate: true,
      disable_bg: false,
      animate_bg: true,
      show_portraits: false,
      disable_audio: true,
      dark_mode: true,
    });

    ui.saveSettings();
    expect(JSON.parse(localStorage.getItem('dnt:a513a6fa-16c8-4cdf-a385-0e359a976a66:settings-old')!)).toEqual({
      animate: true,
      disableBg: false,
      animateBg: true,
      showPortraits: false,
      disableAudio: true,
      darkMode: true,
    });

    Object.assign(ui, { animate: false, show_portraits: true, disable_audio: false });
    ui.loadSettings();
    expect(ui.animate).toBe(true);
    expect(ui.show_portraits).toBe(false);
    expect(ui.disable_audio).toBe(true);
  });
});
