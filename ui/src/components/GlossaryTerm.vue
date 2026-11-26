<script setup lang="ts">
// The Desk's own person/party tooltip — the first time it has ever shown one
// (§4 of this task's brief: the Vue app has rendered the glossary as plain
// stripped text since phase 2, so it never had a tooltip at all). Positioned
// with @floating-ui/vue's useFloating (not hand-rolled). Prose.vue owns ONE
// instance and re-points it (via the `anchor`/`term-id` props) at whichever
// `[data-term]` span is currently hovered — same "one shared tooltip" shape
// as the old shell's `_tipEl` (out/html/game.js).
//
// The DATA composed here is the same set `out/html/game.js`'s
// renderTipContent builds — title -> subtitle -> img -> "Leader:" (from
// tooltip.q.ledBy, live Q) -> ideology (tooltip.q.ideology references live Q;
// tooltip.ideology is a localized literal) -> "Allegiance(s):" (from
// gameLib.allegiances[termId](Q), source/lib/allegiances.js) — reproduced
// from that function directly (grepped and read, not guessed), rendered here
// as the Desk's own paper-styled markup rather than copying its HTML.
import { computed, ref, watch } from 'vue';
import { useI18n } from 'vue-i18n';
import { arrow, autoUpdate, flip, offset, shift, useFloating } from '@floating-ui/vue';
import { useGameStore } from '../stores/game';
import { useGlossary } from '../glossary/useGlossary';
import '../styles/tooltips.css';

const props = defineProps<{
  termId: string;
  anchor: Element | null;
}>();

const { t } = useI18n();
const game = useGameStore();
const { termFor, colourValue, allegiancesFor } = useGlossary();

const reference = ref<Element | null>(null);
const floating = ref<HTMLElement | null>(null);
const arrowElement = ref<HTMLElement | null>(null);
watch(() => props.anchor, (el) => { reference.value = el; }, { immediate: true });

const { floatingStyles, middlewareData, placement } = useFloating(reference, floating, {
  placement: 'top',
  whileElementsMounted: autoUpdate,
  middleware: [offset(10), flip(), shift({ padding: 8 }), arrow({ element: arrowElement })],
});

const term = computed(() => termFor(props.termId));
const tooltip = computed(() => term.value?.tooltip);

const baseUrl = import.meta.env.BASE_URL;
const personIcon = 'img/person_icon.svg';
const failedImage = ref<string>();
watch(() => props.termId, () => { failedImage.value = undefined; });
const imgPath = computed(() => {
  const path = tooltip.value?.img;
  if (failedImage.value === personIcon) return undefined;
  if (path && failedImage.value !== path) return path;
  if (allegiances.value.length) return personIcon;
  return undefined;
});

// "Leader: <live Q value>" ONLY when that Q key actually exists right now;
// otherwise fall back to the term's own static infoDesc (a DIFFERENT field —
// this is NOT "show ledBy literally", matching renderTipContent exactly).
const ledByText = computed<string | undefined>(() => {
  const key = tooltip.value?.q?.ledBy;
  if (key && Object.prototype.hasOwnProperty.call(game.q, key)) return String(game.q[key]);
  return undefined;
});
const infoDesc = computed(() => tooltip.value?.infoDesc);

// Literal descriptions are already localized by the glossary registry getter.
// Quality references remain identifiers, even when the quality is absent.
const ideologyText = computed<string | undefined>(() => {
  const key = tooltip.value?.q?.ideology;
  if (key && Object.prototype.hasOwnProperty.call(game.q, key)) {
    const value = String(game.q[key]);
    return game.adapter?.translate(value) ?? value;
  }
  return tooltip.value?.ideology;
});

const allegiances = computed(() => {
  void game.frame;
  return allegiancesFor(props.termId).map((entry) => ({
    ...entry,
    note: entry.note ? game.adapter?.translate(entry.note) ?? entry.note : undefined,
  }));
});
const allegianceLabel = computed(() =>
  allegiances.value.length > 1 ? t('desk.glossary.allegiances') : t('desk.glossary.allegiance'),
);
</script>

<template>
  <Teleport to="body">
    <div
      v-if="tooltip"
      ref="floating"
      :style="[floatingStyles, { '--tooltip-accent': colourValue(term?.colour) }]"
      class="glossary-popover"
      :data-placement="placement"
      role="tooltip"
      data-test="glossary-popover"
    >
      <img
        v-if="imgPath"
        :key="termId + imgPath"
        :src="`${baseUrl}${imgPath}`"
        :alt="`${tooltip.title} image`"
        class="popover-img"
        @error="failedImage = imgPath"
      />
      <div class="popover-text">
        <div class="popover-title">{{ tooltip.title }}</div>
        <div v-if="tooltip.subtitle" class="popover-subtitle">{{ tooltip.subtitle }}</div>
        <div v-if="ledByText" class="popover-line">
          {{ t('desk.glossary.leader') }} <span class="popover-ledby">{{ ledByText }}</span>
        </div>
        <div v-else-if="infoDesc" class="popover-line popover-infodesc">{{ infoDesc }}</div>
        <div v-if="ideologyText" class="popover-line popover-ideology">{{ ideologyText }}</div>
        <div v-if="allegiances.length" class="popover-line popover-allegiances" data-test="popover-allegiances">
          {{ allegianceLabel }}
          <template v-for="(a, i) in allegiances" :key="i">
            <span :style="{ color: colourValue(a.colour) }">{{ a.label }}</span><span
              v-if="a.note"
            > ({{ a.note }})</span><span v-if="i < allegiances.length - 1">, </span>
          </template>
        </div>
      </div>
      <span ref="arrowElement" class="popover-arrow" aria-hidden="true"
        :style="{ left: middlewareData.arrow?.x != null ? middlewareData.arrow.x + 'px' : undefined }" />
    </div>
  </Teleport>
</template>
