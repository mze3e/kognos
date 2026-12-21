#!/usr/bin/env node
// Command line entry point for the kognos npm package.

import { VERSION, describe } from "./index.js";

const args = process.argv.slice(2);
const arg = args[0];

if (arg === "--version" || arg === "-v") {
  console.log(`kognos ${VERSION}`);
} else if (arg === "info") {
  for (const [key, value] of Object.entries(describe())) {
    console.log(`${key}: ${value}`);
  }
} else if (arg === undefined || arg === "--help" || arg === "-h") {
  console.log("Usage: kognos [--version] [info]");
} else {
  console.error(`kognos: unknown command '${arg}'`);
  process.exitCode = 2;
}
