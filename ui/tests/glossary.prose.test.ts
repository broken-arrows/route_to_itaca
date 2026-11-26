import { describe, expect, it, afterEach } from 'vitest';
import { mount } from '@vue/test-utils';
import { createPinia, setActivePinia } from 'pinia';
import Prose from '../src/components/Prose.vue';
import { useGameStore } from '../src/stores/game';
import { i18n } from '../src/i18n';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

// No @pinia/testing in this repo (per the task's own ambiguity-resolution
// note: fall back to a real pinia + a seeded store). The store is seeded
// through the SAME path production uses — DendryAdapter.fromJSONText — so
// `game.glossary`/`game.q` are the real computeds, not stand-ins. `data.
// glossary.terms` is added directly to a hand-authored "compiled game"
// object literal, exactly like tests/fixtures/mini-game.ts already does for
// scenes: convertJSONToGame is a plain JSON.parse, so it doesn't care that
// this bypassed the real source/data -> compiler route.
const GAME = {
  scenes: {
    root: {
      id: 'root',
      type: 'scene',
      title: 'Root',
      // artur_mas's allegiances (source/lib/allegiances.js) branch on these —
      // set here so the plural-allegiances test exercises live Q, not a stub.
      onArrival: [{ $code: "Q.dl_formed = true; Q.jxsi_formed = true; Q.ciu_leader = 'Someone';" }],
      content: [{ type: 'paragraph', content: ['Hi.'] }],
      options: [],
    },
  },
  qualities: {},
  qdisplays: {},
  data: {
    glossary: {
      terms: [
        {
          id: 'unaffiliated_witness', match: ['Witness'],
          tooltip: { title: 'Witness', img: 'img/person_icon.svg' },
        },
        {
          id: 'ciu', match: ['CiU', 'ciu'], display: 'CiU', colour: 'ciu',
          tooltip: { title: 'Convergence and Union', img: 'img/parties/logo_ciu.png' },
        },
        {
          id: 'erc', match: ['ERC', 'erc'], display: 'ERC', colour: 'erc',
          tooltip: { title: 'Republican Left', img: 'img/parties/logo_erc.png' },
        },
        {
          id: 'psc', match: ['PSC', 'psc'], display: 'PSC', colour: 'psc',
          tooltip: { title: 'Socialist Party', img: 'img/parties/logo_psc.svg' },
        },
        {
          id: 'llu_s_companys',
          match: ['Companys'],
          display: 'Companys',
          colour: 'erc',
          tooltip: { title: 'Lluís Companys', q: {} },
        },
        {
          id: 'artur_mas',
          match: ['Mas'],
          display: 'Mas',
          colour: 'cdc',
          tooltip: {
            title: 'Artur Mas i Gavarró',
            ideology: 'Center-right Liberalism',
            q: { ledBy: 'ciu_leader' },
          },
        },
      ],
    },
  },
};

function mountProse(html: string) {
  const pinia = createPinia();
  setActivePinia(pinia);
  const store = useGameStore();
  store.initFromText(JSON.stringify(GAME));
  store.newGame();
  return mount(Prose, { props: { html }, global: { plugins: [pinia, i18n] } });
}

describe('Prose', () => {
  afterEach(() => {
    document.body.innerHTML = ''; // teleported popovers land on the real body
  });

  it('shows the placeholder assigned to a glossary entry', async () => {
    const wrapper = mountProse('<span class="term" data-term="unaffiliated_witness">Witness</span>');
    await wrapper.get('[data-term]').trigger('mouseover');
    const tip = document.querySelector('[data-test="glossary-popover"]')!;
    expect(tip.querySelector('img')?.getAttribute('src')).toMatch(/\/img\/person_icon\.svg$/);
    expect(tip.querySelector('[data-test="popover-allegiances"]')).toBeNull();
    wrapper.unmount();
  });

  it('opens the shared glossary tooltip from an SVG map marker', async () => {
    const wrapper = mountProse('<svg><circle data-term="erc" cx="10" cy="10" r="5" /></svg>');
    await wrapper.get('circle').trigger('mouseover');
    expect(document.querySelector('[data-test="glossary-popover"]')?.textContent).toContain('Republican Left');
    wrapper.unmount();
  });

  // Prose.vue has TWO root nodes (the prose div + the conditional popover),
  // so Vue does not auto-forward a caller's class the way a single-root SFC
  // would — every current call site passes its own layout class
  // (cover-prose/option-title/prose), so a silently-dropped class would
  // break real layout with zero jsdom signal (CSS isn't applied in jsdom
  // regardless). Assert the forwarding explicitly.
  it('forwards a caller class onto the prose root (multi-root fallthrough)', () => {
    // wrapper.element/.classes() resolve to VTU's own mount container for a
    // fragment (multi-root) component, not the component's own root — find
    // the actual `.prose` div and check its classes directly.
    const wrapper = mount(Prose, {
      props: { html: 'x' },
      attrs: { class: 'cover-prose' },
      global: { plugins: [createPinia(), i18n] },
    });
    const div = wrapper.find('.prose');
    expect(div.classes()).toContain('cover-prose');
    expect(div.classes()).toContain('prose');
  });

  it('renders engine HTML and colours a glossary term from its token', () => {
    const wrapper = mountProse('<span class="term" data-term="ciu">CiU</span> governs.');
    const term = wrapper.get('[data-term="ciu"]');
    expect(term.attributes('style')).toContain('var(--ciu)');
  });

  it('leaves an unknown term unstyled rather than throwing', () => {
    const wrapper = mountProse('<span class="term" data-term="nope">X</span>');
    expect(wrapper.get('[data-term="nope"]').attributes('style')).toBeUndefined();
  });

  it('hovering a tooltip-bearing term opens a paper popover with its title', async () => {
    const wrapper = mountProse('<span class="term" data-term="llu_s_companys">Companys</span>');
    await wrapper.get('[data-term="llu_s_companys"]').trigger('mouseover');
    const popover = document.querySelector('[data-test="glossary-popover"]');
    expect(popover).not.toBeNull();
    expect(popover!.textContent).toContain('Lluís Companys');
    expect(popover!.querySelector('img')).toBeNull();
  });

  it('a single allegiance renders the SINGULAR "Allegiance:" label, coloured by its token', async () => {
    const wrapper = mountProse('<span class="term" data-term="llu_s_companys">Companys</span>');
    await wrapper.get('[data-term="llu_s_companys"]').trigger('mouseover');
    const line = document.querySelector('[data-test="popover-allegiances"]');
    expect(line!.textContent).toContain('Allegiance:');
    expect(line!.textContent).not.toContain('Allegiances:');
    expect(line!.textContent).toContain('ERC');
    const ercSpan = Array.from(line!.querySelectorAll('span')).find((s) => s.textContent === 'ERC');
    expect(ercSpan!.getAttribute('style')).toContain('var(--erc)');
  });

  it('multiple allegiances render the PLURAL "Allegiances:" label and the live "Leader:" Q value', async () => {
    const wrapper = mountProse('<span class="term" data-term="artur_mas">Mas</span>');
    await wrapper.get('[data-term="artur_mas"]').trigger('mouseover');
    const popover = document.querySelector('[data-test="glossary-popover"]')!;
    const line = document.querySelector('[data-test="popover-allegiances"]')!;
    expect(line.textContent).toContain('Allegiances:');
    expect(line.textContent).toContain('CDC');
    expect(line.textContent).toContain('CiU');
    expect(line.textContent).toContain('DL');
    expect(line.textContent).toContain('JxSí');
    // ledBy: Q.ciu_leader was set to 'Someone' by root's onArrival above.
    expect(popover.textContent).toContain('Leader:');
    expect(popover.textContent).toContain('Someone');
  });

  it('moving the pointer off the term closes the popover', async () => {
    const wrapper = mountProse(
      '<span class="term" data-term="llu_s_companys">Companys</span> <span id="plain">plain</span>',
    );
    const term = wrapper.get('[data-term="llu_s_companys"]');
    await term.trigger('mouseover');
    expect(document.querySelector('[data-test="glossary-popover"]')).not.toBeNull();

    const plain = wrapper.get('#plain').element;
    await term.trigger('mouseout', { relatedTarget: plain });
    expect(document.querySelector('[data-test="glossary-popover"]')).toBeNull();
  });

  it('opens a Generalitat coalition tooltip with authored summary and ordered formal-member logos', async () => {
    const wrapper = mountProse(
      'ERC <span class="generalitat-coalition" data-parties="erc psc" ' +
      'data-summary="Majority government - 74/68">coalition government</span>',
    );
    await wrapper.get('.generalitat-coalition').trigger('mouseover');
    const popover = document.querySelector('[data-test="coalition-popover"]')!;
    expect(popover.textContent).toContain('Generalitat de Catalunya');
    expect(popover.textContent).toContain('Majority government - 74/68');
    expect(popover.textContent).not.toContain('seats');
    expect(Array.from(popover.querySelectorAll('[data-party]')).map((el) => el.getAttribute('data-party')))
      .toEqual(['erc', 'psc']);
    expect(popover.querySelector('[data-test="coalition-logos"]')?.nextElementSibling?.classList)
      .toContain('popover-title');
    expect(wrapper.get('.generalitat-coalition').attributes('style'))
      .toContain('--coalition-tooltip-color: var(--erc)');
    expect((popover as HTMLElement).style.getPropertyValue('--coalition-tooltip-color'))
      .toBe('var(--erc)');
  });

  it('translates an inline coalition summary when the locale changes without changing its authored attributes', async () => {
    const wrapper = mountProse(
      '<span class="generalitat-coalition" data-parties="erc psc" ' +
      'data-summary="Majority government - 74 / 68">coalition government</span>',
    );
    const store = useGameStore();
    const catalog = JSON.parse(readFileSync(resolve(import.meta.dirname, '../../source/locales/ca/content.json'), 'utf8'));
    const translated = catalog['Majority government - {seats}/{majority}']
      .replace('{seats}', '74').replace('{majority}', '68');
    await wrapper.get('.generalitat-coalition').trigger('mouseover');
    store.adapter!.setLocale('ca', catalog);
    store.frame = { ...store.frame! };
    await wrapper.vm.$nextTick();
    const popover = document.querySelector('[data-test="coalition-popover"]')!;
    expect(popover.textContent).toContain(translated);
    expect(wrapper.get('.generalitat-coalition').attributes('data-summary')).toBe('Majority government - 74 / 68');
    store.adapter!.setLocale('en', {});
    store.frame = { ...store.frame! };
    await wrapper.vm.$nextTick();
    expect(popover.textContent).toContain('Majority government - 74 / 68');
  });

  it('uses the pinned Gobierno and Ajuntament titles and supports caretaker copy', async () => {
    const gobierno = mountProse(
      '<span class="gobierno-coalition" data-parties="ciu" ' +
      'data-summary="Caretaking capacities only">caretaker government</span>',
    );
    await gobierno.get('.gobierno-coalition').trigger('mouseover');
    expect(document.querySelector('[data-test="coalition-popover"]')?.textContent)
      .toContain('Gobierno de España');
    gobierno.unmount();
    document.querySelector('[data-test="coalition-popover"]')?.remove();

    const ajuntament = mountProse(
      '<span class="ajuntament-coalition" data-parties="erc" ' +
      'data-summary="Minority government - 10/21">government</span>',
    );
    await ajuntament.get('.ajuntament-coalition').trigger('mouseover');
    expect(document.querySelector('[data-test="coalition-popover"]')?.textContent)
      .toContain('Ajuntament de Barcelona');
  });

  it('re-decorates and closes any open popover when html changes', async () => {
    const wrapper = mountProse('<span class="term" data-term="llu_s_companys">Companys</span>');
    await wrapper.get('[data-term="llu_s_companys"]').trigger('mouseover');
    expect(document.querySelector('[data-test="glossary-popover"]')).not.toBeNull();

    await wrapper.setProps({ html: '<span class="term" data-term="ciu">CiU</span>' });
    expect(document.querySelector('[data-test="glossary-popover"]')).toBeNull();
    expect(wrapper.get('[data-term="ciu"]').attributes('style')).toContain('var(--ciu)');
  });

  // Task 6: Prose hosts `[data-widget]` markers left by engine-authored HTML
  // — this REPLACES the `mount-registry` sketch in desk_ui_plan.md §6.
  //
  // WidgetHost is mounted via the low-level `render()` API into the marker
  // element directly (see Prose.vue's `mountWidgets`) rather than as a vnode
  // child of Prose's own render output, so it is a SEPARATE render root —
  // `wrapper.findComponent()` (which walks Prose's own internal component
  // tree) cannot see into it. Assert on the real DOM it produces instead
  // (exactly how the existing glossary tests already treat v-html content).
  describe('widget hosting', () => {
    it('mounts the registered component for a data-widget marker', () => {
      // hemicycle stopped being a stub in phase 2.5 Task 7 — assert on the
      // real Hemicycle component's own root instead of the retired
      // `[data-widget-stub]` marker (`data-props` here carries no real
      // `seats`, so it renders its empty-state <svg>, which is exactly what
      // this test needs: proof Prose mounted the REGISTERED component).
      const wrapper = mountProse('<div data-widget="hemicycle" data-props=\'{"seatsKey":"x"}\'></div>');
      expect(wrapper.find('svg.hemicycle').exists()).toBe(true);
    });

    it('renders the striped placeholder for an unregistered widget name', () => {
      const wrapper = mountProse('<div data-widget="nope"></div>');
      expect(wrapper.find('.widget-placeholder').exists()).toBe(true);
      expect(wrapper.find('[data-widget-missing="nope"]').exists()).toBe(true);
    });

    it('unmounts the old widget and mounts the new one when html changes', async () => {
      // hemicycle (real, Task 7) → achievement-gallery (real, Task 8) —
      // deliberately mismatched so the two assertions below can only pass
      // if the OLD widget actually unmounted, not merely if a second one
      // mounted alongside it. No achievements registry on this test's
      // fixture game (data.achievements is absent), so the gallery renders
      // its real empty state (mounted, zero rows) — exactly what proves
      // Prose mounted the REGISTERED component, not a placeholder.
      const wrapper = mountProse('<div data-widget="hemicycle"></div>');
      expect(wrapper.find('svg.hemicycle').exists()).toBe(true);

      await wrapper.setProps({ html: '<div data-widget="achievement-gallery"></div>' });
      expect(wrapper.find('svg.hemicycle').exists()).toBe(false);
      expect(wrapper.find('[data-test="achievement-gallery"]').exists()).toBe(true);
    });

    it('does not parse configFrom itself — passes the marker straight to WidgetHost', () => {
      // WidgetHost is the ONLY thing that resolves `configFrom` against Q
      // (its own header comment states the invariant). This just proves
      // Prose does not choke on / strip a configFrom-bearing marker — the
      // resolution itself is WidgetHost's own responsibility, covered by
      // widget.host.test.ts. Asserting on the real Hemicycle root also
      // proves the component tolerates a configFrom key with nothing behind
      // it in Q (this mount's pinia store never set
      // `parlament_coalition_config`) without throwing.
      const wrapper = mountProse(
        '<div data-widget="hemicycle" data-props=\'{"configFrom":"parlament_coalition_config"}\'></div>',
      );
      expect(wrapper.find('svg.hemicycle').exists()).toBe(true);
    });
  });
});
