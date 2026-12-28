import test from "node:test";
import assert from "node:assert/strict";

import { markdownColor, paletteFrom, parseStyle, roleColor } from "../dist/theme.mjs";

test("parseStyle reads foreground, background and attributes", () => {
  assert.deepEqual(parseStyle("#cffafe on #083344"), {
    color: "#cffafe",
    backgroundColor: "#083344",
  });
  assert.deepEqual(parseStyle("on #083344"), { backgroundColor: "#083344" });
  assert.deepEqual(parseStyle("#f87171 bold"), { color: "#f87171", bold: true });
  assert.deepEqual(parseStyle("reverse"), { inverse: true });
  assert.deepEqual(parseStyle(undefined), {});
});

test("paletteFrom falls back to distinct named Ink colours", () => {
  const palette = paletteFrom(undefined);
  assert.equal(palette.primary, "cyan");
  assert.equal(palette.muted, "gray");
  assert.equal(palette.dark, true);
  const roles = [
    palette.userEcho,
    palette.assistant,
    palette.thinking,
    palette.tool,
    palette.system,
    palette.error,
  ];
  assert.equal(new Set(roles).size, roles.length);
  assert.notEqual(palette.userEcho, palette.primary);
});

test("paletteFrom consumes the Python token map including role tokens", () => {
  const palette = paletteFrom(
    {
      primary: "#22d3ee",
      muted: "#6b7280 dim",
      assistant: "#c4b5fd",
      system: "#8b95ad",
      userEcho: "#e8c07a",
      thinking: "#94a3b8",
      tool: "#a5b4fc",
      error: "#f87171",
      statusBg: "#083344",
      statusFg: "#cffafe",
    },
    false,
  );
  assert.equal(palette.primary, "#22d3ee");
  assert.equal(palette.muted, "#6b7280");
  assert.equal(palette.assistant, "#c4b5fd");
  assert.equal(palette.system, "#8b95ad");
  assert.equal(palette.userEcho, "#e8c07a");
  assert.equal(palette.statusBg, "#083344");
  assert.equal(palette.dark, false);
});

test("roleColor and markdownColor always return explicit colours and separate system from error", () => {
  const palette = paletteFrom(undefined);
  for (const kind of ["user", "assistant", "thinking", "tool", "system", "error"]) {
    assert.ok(roleColor(kind, palette), `missing color for ${kind}`);
  }
  assert.notEqual(roleColor("system", palette), roleColor("error", palette));
  assert.equal(roleColor("assistant", palette), palette.assistant);
  for (const kind of ["paragraph", "list", "code", "quote", "heading", "rule"]) {
    assert.ok(markdownColor(kind, palette), `missing markdown color for ${kind}`);
  }
  assert.equal(markdownColor("paragraph", palette), palette.assistant);
  assert.equal(markdownColor("list", palette), palette.assistant);
  assert.equal(markdownColor("code", palette), palette.assistant);
  assert.equal(markdownColor("quote", palette), palette.assistant);
});
