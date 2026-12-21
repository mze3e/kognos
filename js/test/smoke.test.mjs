import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { VERSION, describe } from "../index.js";

const cli = fileURLToPath(new URL("../cli.js", import.meta.url));

test("VERSION is 0.0.1", () => {
  assert.equal(VERSION, "0.0.1");
});

test("describe() returns package metadata", () => {
  const info = describe();
  assert.equal(info.name, "Kognos");
  assert.equal(info.version, "0.0.1");
  assert.equal(info.homepage, "https://github.com/mze3e/kognos");
});

test("CLI --version", () => {
  const out = execFileSync(process.execPath, [cli, "--version"], { encoding: "utf8" });
  assert.equal(out.trim(), "kognos 0.0.1");
});

test("CLI info", () => {
  const out = execFileSync(process.execPath, [cli, "info"], { encoding: "utf8" });
  assert.match(out, /version: 0\.0\.1/);
});
