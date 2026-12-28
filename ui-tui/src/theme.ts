/**
 * Rich-style -> Ink palette bridge.
 *
 * The Python side owns the theme (tokens are Rich style fragments like
 * "#22d3ee bold"). Ink accepts hex colours directly, so the frontend only has
 * to parse the fragment and pick the attributes it understands; it never
 * re-derives a colour of its own.
 */

export interface ParsedStyle {
  color?: string;
  backgroundColor?: string;
  bold?: boolean;
  dim?: boolean;
  italic?: boolean;
  inverse?: boolean;
}

const HEX = /^#[0-9a-fA-F]{6}$/;

export function parseStyle(style?: string): ParsedStyle {
  const parsed: ParsedStyle = {};
  const parts = String(style || "").split(/\s+/).filter(Boolean);
  for (let index = 0; index < parts.length; index += 1) {
    const part = parts[index];
    if (part === "on") {
      const next = parts[index + 1];
      if (next && HEX.test(next)) {
        parsed.backgroundColor = next;
        index += 1;
      }
      continue;
    }
    if (HEX.test(part)) {
      if (!parsed.color) parsed.color = part;
      continue;
    }
    if (part === "bold") parsed.bold = true;
    else if (part === "dim") parsed.dim = true;
    else if (part === "italic") parsed.italic = true;
    else if (part === "reverse") parsed.inverse = true;
  }
  return parsed;
}

export interface Palette {
  dark: boolean;
  primary: string;
  accent: string;
  muted: string;
  text: string;
  assistant: string;
  system: string;
  border: string;
  warn: string;
  error: string;
  ok: string;
  tool: string;
  thinking: string;
  userEcho: string;
  statusBg: string;
  statusFg: string;
  selectionBg: string;
  selectionFg: string;
}

/** Named Ink colours are the fallback when a token is absent. */
export function paletteFrom(
  styles?: Record<string, string>,
  dark = true,
): Palette {
  const color = (token: string, fallback: string): string =>
    parseStyle(styles?.[token]).color || fallback;
  return {
    dark,
    primary: color("primary", "cyan"),
    accent: color("accent", "cyan"),
    muted: color("muted", "gray"),
    text: color("text", "white"),
    assistant: color("assistant", "white"),
    system: color("system", "yellow"),
    border: color("border", "gray"),
    warn: color("warn", "yellow"),
    error: color("error", "red"),
    ok: color("ok", "green"),
    tool: color("tool", "blue"),
    thinking: color("thinking", "gray"),
    userEcho: color("userEcho", "green"),
    statusBg: color("statusBg", "black"),
    statusFg: color("statusFg", "white"),
    selectionBg: color("selectionBg", "blue"),
    selectionFg: color("selectionFg", "white"),
  };
}

export function roleColor(
  kind: "user" | "assistant" | "thinking" | "tool" | "system" | "error",
  palette: Palette,
): string {
  switch (kind) {
    case "user":
      return palette.userEcho;
    case "assistant":
      return palette.assistant;
    case "thinking":
      return palette.thinking;
    case "tool":
      return palette.tool;
    case "system":
      return palette.system;
    case "error":
      return palette.error;
  }
}

export function markdownColor(
  kind: "paragraph" | "heading" | "code" | "list" | "quote" | "rule",
  palette: Palette,
): string {
  switch (kind) {
    case "heading":
      return palette.primary;
    case "rule":
      return palette.muted;
    case "code":
    case "list":
    case "paragraph":
    case "quote":
      return palette.assistant;
  }
}
