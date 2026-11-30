#!/usr/bin/env node
// Build-time injection of the backend API base for Vercel.
//
// Vercel environment variables are available to build commands but are NOT
// automatically exposed to browser JavaScript. This script is the Vercel
// `buildCommand`: it copies the static frontend into a gitignored output
// directory and, when VEHICLE_IQ_API_BASE is set, injects an inline script
// that defines window.__VEHICLE_IQ_API_BASE__ immediately BEFORE app.js so the
// resolver in app.js sees it. When the variable is absent (local development)
// no injection happens and the frontend falls back to window.location.origin.
import { promises as fs } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SOURCE = __dirname;
const DEFAULT_OUTPUT = path.join(SOURCE, '.vercel-dist');
const OUTPUT = process.env.OUT_DIR
  ? path.resolve(process.env.OUT_DIR)
  : DEFAULT_OUTPUT;
const ENV_VAR = 'VEHICLE_IQ_API_BASE';
const GLOBAL_NAME = 'window.__VEHICLE_IQ_API_BASE__';
const APP_SCRIPT_MARKER = '<script src="./app.js" defer></script>';
const IGNORED_TOP_LEVEL = new Set([
  '.vercel-dist',
  'build-api-config.mjs',
]);

async function copyTree(src, dest) {
  await fs.rm(dest, { recursive: true, force: true });
  await fs.mkdir(dest, { recursive: true });
  const entries = await fs.readdir(src, { withFileTypes: true });
  for (const entry of entries) {
    if (IGNORED_TOP_LEVEL.has(entry.name)) {
      continue;
    }
    const s = path.join(src, entry.name);
    const d = path.join(dest, entry.name);
    if (entry.isDirectory()) {
      await copyTree(s, d);
    } else {
      await fs.copyFile(s, d);
    }
  }
}

function injectIntoHtml(html, apiBase) {
  if (!apiBase) {
    return html;
  }
  const clean = apiBase.replace(/\/+$/, '').replace(/"/g, '\\"');
  const script = `<script>${GLOBAL_NAME}="${clean}";</script>\n    `;
  if (!html.includes(APP_SCRIPT_MARKER)) {
    throw new Error('app.js script marker not found in index.html');
  }
  return html.replace(APP_SCRIPT_MARKER, script + APP_SCRIPT_MARKER);
}

export async function buildFrontend({ apiBase } = {}) {
  await copyTree(SOURCE, OUTPUT);
  const htmlPath = path.join(OUTPUT, 'index.html');
  const html = await fs.readFile(htmlPath, 'utf8');
  const nextHtml = injectIntoHtml(html, apiBase);
  await fs.writeFile(htmlPath, nextHtml, 'utf8');
  return { output: OUTPUT, apiBase: apiBase || null };
}

// CLI entry point (used by Vercel's buildCommand).
const isMain =
  process.argv[1] &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  buildFrontend({ apiBase: process.env[ENV_VAR] || '' })
    .then((result) => console.log(`vercel build done -> ${result.output}`))
    .catch((error) => {
      console.error(error);
      process.exit(1);
    });
}
