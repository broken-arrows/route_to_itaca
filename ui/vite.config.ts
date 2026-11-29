/// <reference types="vitest/config" />
import { defineConfig } from 'vite';
import vue from '@vitejs/plugin-vue';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { gameAssets } from './vite-plugin-game-assets';

const require = createRequire(import.meta.url);

export default defineConfig({
  base: './',
  // Serve canonical source/img and runtime catalogs in development; validate
  // and publish them beside the compiled game in a standalone production build.
  plugins: [vue(), gameAssets(), {
    name: 'ui-licenses',
    generateBundle() {
      for (const family of ['cooper-hewitt', 'raleway', 'mazius']) {
        this.emitFile({
          type: 'asset',
          fileName: `licenses/${family}.txt`,
          source: readFileSync(new URL(`./src/assets/fonts/${family}/LICENSE.txt`, import.meta.url), 'utf8'),
        });
      }
      this.emitFile({
        type: 'asset',
        fileName: 'licenses/dendrynexus-ten.txt',
        source: readFileSync(require.resolve('dendrynexus-ten/LICENSE')),
      });
      this.emitFile({
        type: 'asset',
        fileName: 'licenses/fflate.txt',
        source: readFileSync(join(dirname(require.resolve('fflate/package.json')), 'LICENSE'), 'utf8'),
      });
    },
  }],
  server: {
    fs: {
      // `src/game-bindings.ts` imports the game's macro simulation from
      // `source/lib/index.js` — the GAME's own code, handed to the engine via
      // `setGameLib` (see that file's header). It lives outside this Vite root,
      // and `ui/package-lock.json` makes Vite's workspace-root search stop AT
      // `ui/`, so the default fs.allow does not cover it: a cold request for
      // `/@fs/…/source/lib/index.js` 403s. (It happens to succeed once the
      // module graph is warm from `/src/main.ts`, which is an implementation
      // detail of Vite's serving check — do not rely on it.) Allow the repo
      // root explicitly. Dev-server only; the production build resolves the
      // import through Rollup and needs nothing here.
      allow: ['..'],
    },
  },
  optimizeDeps: {
    // Prebundle the CommonJS engine entrypoints used by the new UI at cold start.
    include: [
      'dendrynexus-ten/lib/engine.js',
      'dendrynexus-ten/lib/localization.js',
      'dendrynexus-ten/lib/ui/content/html.js',
      'dendrynexus-ten/lib/persistence.js',
    ],
  },
  build: {
    // The game library is also CommonJS and lives outside node_modules.
    commonjsOptions: {
      include: [/node_modules/, /source[\\/]lib/],
    },
  },
  test: {
    environment: 'jsdom',
    // Simulation-heavy files contend for CPU at the default worker count.
    maxWorkers: 4,
  },
});
