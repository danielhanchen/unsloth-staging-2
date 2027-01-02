// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { stringifyToolResult, stripAnsi } from "../../lib/strip-ansi";

const TRUNCATION_FOOTER_MARKER = "\n\n... (truncated";

// Backend _truncate's middle cut.
const OMITTED_GAP = "\n... [output omitted] ...\n";
// Numbered copies of omitted lines stand in that gap, for the model.
const OMITTED_MATCHES = "Lines of it about the request:\n";

// Backend _without_redraws's footer.
const REDRAW_NOTICE =
  /(?:^|\n\n)\(Each progress bar is shown in its last state only(?:; [^)\n]+)?\.\)/g;
const EARLIER_STATES = "\nEarlier states about the request:\n";
const LINE_NUMBER_PREFIX = /^\[line \d+\] /;
const MIN_REDRAWN_CHARS = 1000;

const TIMEOUT_STATUS_TAIL = /\nExecution timed out after \d+ seconds\.$/;

// Backend indents these only in result.
const SENTINEL_LINE = /^(__TABLE__:|__FOLDER__:|__FILES__:|__IMAGES__:|__RAG_SOURCES__:)/gm;

function defuseSentinels(text: string): string {
  return text.replace(SENTINEL_LINE, " $1");
}

function lastRedrawNotice(text: string): RegExpExecArray | null {
  let match: RegExpExecArray | null = null;
  REDRAW_NOTICE.lastIndex = 0;
  for (let hit = REDRAW_NOTICE.exec(text); hit; hit = REDRAW_NOTICE.exec(text)) {
    match = hit;
  }
  return match;
}

function splitRedrawFooter(
  text: string,
  allowHint: boolean,
  fullLines: Set<string>,
): { body: string; hint: string } | null {
  const match = lastRedrawNotice(text);
  if (!match) {
    return null;
  }
  let rest = text.slice(match.index + match[0].length);
  let hint = "";
  if (allowHint && rest) {
    const lines = rest.split("\n");
    let cut = lines.length;
    while (
      cut > 1 &&
      lines[cut - 1].startsWith("Hint:") &&
      !fullLines.has(lines[cut - 1].trimEnd())
    ) {
      cut -= 1;
    }
    if (cut < lines.length) {
      hint = `\n${lines.slice(cut).join("\n")}`;
      rest = lines.slice(0, cut).join("\n");
    }
  }
  if (rest) {
    if (!rest.startsWith(EARLIER_STATES)) {
      return null;
    }
    const quoted = rest.slice(EARLIER_STATES.length).split("\n");
    if (!quoted.length || !LINE_NUMBER_PREFIX.test(quoted[0])) {
      return null;
    }
    for (const line of quoted) {
      const bare = line.replace(LINE_NUMBER_PREFIX, "").trimEnd();
      if (bare && !fullLines.has(bare)) {
        return null;
      }
    }
  }
  return { body: text.slice(0, match.index), hint };
}

function linesInOrder(fullLines: string[], parts: string[], partialEdges: boolean): boolean {
  let cursor = 0;
  for (let p = 0; p < parts.length; p++) {
    const rawLines = parts[p].split("\n");
    for (let i = 0; i < rawLines.length; i++) {
      const line = rawLines[i].trimEnd();
      if (!line) {
        continue;
      }
      const prefixOk = partialEdges && p === 0 && i === rawLines.length - 1;
      const suffixOk = partialEdges && p > 0 && i === 0;
      let found = -1;
      let exact = false;
      for (let j = cursor; j < fullLines.length; j++) {
        const candidate = fullLines[j];
        if (candidate === line) {
          found = j;
          exact = true;
          break;
        }
        if ((prefixOk && candidate.startsWith(line)) || (suffixOk && candidate.endsWith(line))) {
          found = j;
          break;
        }
      }
      if (found === -1) {
        return false;
      }
      cursor = exact ? found + 1 : found;
    }
  }
  return true;
}

export function shouldPreserveFullOutput(rawFull: string, rawResult: string): boolean {
  const full = defuseSentinels(rawFull);
  const result = defuseSentinels(rawResult);
  if (!full) {
    return false;
  }
  if (result.includes(TRUNCATION_FOOTER_MARKER)) {
    return true;
  }
  if (full.length > result.length) {
    return true;
  }
  const core = full.trim();
  return core.length > 0 && !result.includes(core);
}

export function preferFullToolOutput(rawFull: string, rawResult: string): string {
  const full = defuseSentinels(rawFull);
  const result = defuseSentinels(rawResult);
  if (!shouldPreserveFullOutput(full, result)) {
    return result;
  }
  const status = result.match(TIMEOUT_STATUS_TAIL)?.[0] ?? "";
  const body = status ? result.slice(0, result.length - status.length) : result;
  const marker = body.indexOf(TRUNCATION_FOOTER_MARKER);
  const core = marker === -1 ? body : body.slice(0, marker);
  if (!core || full === body || full.startsWith(core)) {
    return status ? `${full.replace(/\s+$/, "")}\n\n${status.trimStart()}` : full;
  }
  const [, exit = "", shown = core] = core.match(
    /^((?:Exit code -?\d+|The [a-z ]+ \(exit code 1\)):\n(?:(?:\[The program was killed|Stopped: this call )[^\n]*\n)*)([\s\S]*)$/,
  ) ?? [];
  const rawParts = shown
    .split(OMITTED_GAP)
    .filter((part, index) => index === 0 || !part.startsWith(OMITTED_MATCHES));
  const fullLines = full.split("\n").map((line) => line.trimEnd());
  const tailIndex = rawParts.length - 1;
  const redraw = splitRedrawFooter(rawParts[tailIndex], marker === -1, new Set(fullLines));
  if (redraw) {
    rawParts[tailIndex] = redraw.body;
  }
  const [start, ...parts] = rawParts;
  const exact = !redraw && full.startsWith(start) && parts.every((part) => full.includes(part));
  const settled =
    (redraw !== null || marker !== -1) &&
    (rawParts.some((part) => part.trim())
      ? linesInOrder(fullLines, rawParts, marker !== -1)
      : redraw !== null && full.length >= MIN_REDRAWN_CHARS);
  if (exact || settled) {
    const hint =
      marker !== -1
        ? body.slice(marker).match(/\nHint:[\s\S]*$/)?.[0] ?? ""
        : redraw?.hint ?? "";
    const combined = `${exit}${full}${hint}`;
    return status ? `${combined.replace(/\s+$/, "")}\n\n${status.trimStart()}` : combined;
  }
  return `${full.replace(/\s+$/, "")}\n\n${result}`;
}

export function toolResultText(result: unknown): string {
  return typeof result === "string" ? result : stringifyToolResult(result);
}

export function preferSanitizedFullToolOutput(
  full: string,
  result: string,
): string {
  // Strip separately, or an open escape eats the rest.
  const status = result.match(TIMEOUT_STATUS_TAIL)?.[0] ?? "";
  const body = status ? result.slice(0, result.length - status.length) : result;
  const footer = body.lastIndexOf(TRUNCATION_FOOTER_MARKER);
  const redraw = lastRedrawNotice(footer === -1 ? body : body.slice(0, footer))?.index ?? -1;
  const cuts = [redraw, footer].filter((i) => i > 0).sort((a, b) => a - b);
  let clean = "";
  let prev = 0;
  for (const cut of cuts) {
    clean += stripAnsi(body.slice(prev, cut));
    prev = cut;
  }
  clean += stripAnsi(body.slice(prev));
  return preferFullToolOutput(stripAnsi(full), clean + status);
}
