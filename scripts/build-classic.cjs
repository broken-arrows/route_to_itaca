"use strict";

const { execFileSync } = require("node:child_process");
const { copyFileSync } = require("node:fs");
const path = require("node:path");

const root = path.resolve(__dirname, "..");
execFileSync(process.execPath, [
  require.resolve("dendrynexus-ten/lib/cli/main.js"), "make-html",
  "--publish-game-lib", "--publish-game-assets", ...process.argv.slice(2),
], { cwd: root, stdio: "inherit" });
copyFileSync(
  require.resolve("dendrynexus-ten/LICENSE"),
  path.join(root, "out/html/lib/dendrynexus-ten.LICENSE.txt"),
);
