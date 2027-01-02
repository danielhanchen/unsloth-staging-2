// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { preferFullToolOutput, preferSanitizedFullToolOutput, toolResultText } = await import(
  "../src/features/chat/tool-output-result.ts"
);

// A truncated result replaced by the live stream must re-attach the backend's timeout sentence.
const SENTENCE = "Execution timed out after 300 seconds.";
const HEAD = "x".repeat(40);
const STREAM = `${"x".repeat(200)}\n`;
const NOTICE =
  "\n\n... (truncated to 40 chars for the model; 201 chars total. The full output is " +
  "not retained here; any files the code wrote persist in the working directory.)";

test("a truncated timed-out card still says the call timed out", () => {
  const card = preferFullToolOutput(STREAM, `${HEAD}${NOTICE}\n${SENTENCE}`);

  assert.ok(card.startsWith(HEAD), "the stream was not preserved");
  assert.ok(card.includes(SENTENCE), "the card no longer says the call timed out");
  assert.equal(card.split(SENTENCE).length - 1, 1);
  assert.ok(!card.includes(NOTICE.trimStart()), "the model's cap notice leaked into the card");
});

test("a completed truncated card still shows the stream alone", () => {
  assert.equal(preferFullToolOutput(STREAM, `${HEAD}${NOTICE}`), STREAM);
});

test("an untruncated timed-out card is left exactly as the backend wrote it", () => {
  const result = `progress\n\n${SENTENCE}`;

  assert.equal(preferFullToolOutput("progress\n", result), result);
});

test("a failed call still re-attaches its exit prefix rather than the timeout one", () => {
  assert.equal(preferFullToolOutput("boom\n", "Exit code 1:\nboom\n"), "Exit code 1:\nboom\n");
});

test("a truncated failed card keeps the reason and shows the output once", () => {
  for (const reason of [
    "[The program was killed, most often because it used too much memory.]\n",
    "Stopped: this call used more than the 4 GB sandbox memory limit (Settings > Security > Memory limit).\n",
  ]) {
    const prefix = `Exit code -9:\n${reason}`;
    assert.equal(preferFullToolOutput(STREAM, `${prefix}${HEAD}${NOTICE}`), `${prefix}${STREAM}`);
  }
});

test("a truncated search without a hit keeps its answer and shows the output once", () => {
  const prefix = "The last search found no match (exit code 1):\n";
  assert.equal(preferFullToolOutput(STREAM, `${prefix}${HEAD}${NOTICE}`), `${prefix}${STREAM}`);
});

test("a failed card cut in the middle keeps its status first and shows the output once", () => {
  const stream = Array.from({ length: 90 }, (_, i) => `row ${i}\n`).join("");
  const gap = "\n... [output omitted] ...\n";
  for (const reason of [
    "",
    "[The program was killed, most often because it used too much memory.]\n",
  ]) {
    const prefix = `Exit code -9:\n${reason}`;
    for (const middle of [gap, `${gap}row 40${gap}`]) {
      const result = `${prefix}${stream.slice(0, 60)}${middle}${stream.slice(-60)}${NOTICE}`;
      assert.equal(preferFullToolOutput(stream, result), `${prefix}${stream}`);
    }
    for (const kept of [
      `another start${gap}${stream.slice(-60)}`,
      `${stream.slice(0, 60)}${gap}an end past the stream's cap\n`,
    ]) {
      const other = `${prefix}${kept}${NOTICE}`;
      assert.equal(preferFullToolOutput(stream, other), `${stream.trimEnd()}\n\n${other}`);
    }
  }
});

test("a stream whose marker line the backend indented is shown once", () => {
  const timedOut = "progress\n__RAG_SOURCES__:[]\nfinished step\n";
  const timedOutCard = preferFullToolOutput(
    timedOut,
    `progress\n __RAG_SOURCES__:[]\nfinished step\n\n${SENTENCE}`,
  );
  assert.equal(timedOutCard.split("finished step").length - 1, 1, timedOutCard);
  assert.ok(timedOutCard.endsWith(SENTENCE), timedOutCard);

  for (const marker of ["__FILES__:[]", "__FOLDER__:7"]) {
    const completed = `progress\n${marker}\nfinished step\n`;
    const completedCard = preferFullToolOutput(completed, `progress\n ${marker}\nfinished step\n`);
    assert.equal(completedCard.split("finished step").length - 1, 1, completedCard);
  }
});

test("a colored marker line is shown once whether or not the result was truncated", () => {
  // The backend indents only a line-start marker; ANSI stripping moves a colored one there.
  const esc = String.fromCharCode(27);
  const line = `${esc}[31m__FILES__:[]${esc}[0m`;

  const short = `progress\n${line}\nfinished\n`;
  const shortCard = preferSanitizedFullToolOutput(short, `${short}\n${SENTENCE}`);
  assert.equal(shortCard.split("progress").length - 1, 1, shortCard);

  const long = `progress\n${line}\n${"y".repeat(200)}\n`;
  const longCard = preferSanitizedFullToolOutput(long, `progress\n${line}\n${NOTICE}\n${SENTENCE}`);
  assert.equal(longCard.split("progress").length - 1, 1, longCard);
  assert.ok(longCard.endsWith(SENTENCE), longCard);
  assert.ok(!longCard.includes("... (truncated"), longCard);
});

test("an escape sequence the killed program left open does not swallow the timeout status", () => {
  const esc = String.fromCharCode(27);
  const stream = `progress\n${esc}]0;running`;
  const card = preferSanitizedFullToolOutput(stream, `${stream}\n${SENTENCE}`);
  assert.ok(card.endsWith(SENTENCE), JSON.stringify(card));
});

test("the timeout status survives a card built from the raw tool result", () => {
  const esc = String.fromCharCode(27);
  const stream = `progress\n${esc}]0;running`;
  const result = `${stream}\n${SENTENCE}`;
  for (const full of [stream, ""]) {
    const card = preferSanitizedFullToolOutput(full, toolResultText(result));
    assert.ok(card.endsWith(SENTENCE), JSON.stringify(card));
  }
  assert.equal(toolResultText({ ok: true }), '{\n  "ok": true\n}');
});

test("an escape sequence the cap cut open does not repeat the output on a timed-out card", () => {
  const esc = String.fromCharCode(27);
  const bel = String.fromCharCode(7);
  const stream = `progress\n${esc}]0;${"t".repeat(200)}${bel}done with step\n`;
  const result = `progress\n${esc}]0;${"t".repeat(20)}${NOTICE}\n${SENTENCE}`;
  for (const full of [stream, ""]) {
    const card = preferSanitizedFullToolOutput(full, result);
    assert.equal(card.split("progress").length - 1, 1, JSON.stringify(card));
    assert.ok(card.endsWith(SENTENCE), JSON.stringify(card));
  }
});

test("a truncated result that shows its end too shows the output once", () => {
  const lines = Array.from({ length: 90 }, (_, i) => `step ${i}`);
  const stream = `${lines.join("\n")}\nHint: use a GPU\nloss 0.42\n`;
  const gap = "\n... [output omitted] ...\n";
  const end = "step 89\nHint: use a GPU\nloss 0.42\n";
  const matches = "Lines of it about the request:\n[line 41] step 40";
  for (const middle of [gap, `${gap}${matches}${gap}`]) {
    assert.equal(preferFullToolOutput(stream, `step 0\nstep 1${middle}${end}${NOTICE}`), stream);
    const failed = `Exit code 1:\nstep 0${middle}${end}${NOTICE}\nHint: data.csv is missing`;
    assert.equal(
      preferFullToolOutput(stream, failed),
      `Exit code 1:\n${stream}\nHint: data.csv is missing`,
    );
  }
});

test("a settled progress-bar result shows the streamed output once without the model note", () => {
  const bars = Array.from({ length: 60 }, (_, i) => `${i}/59 [00:01<00:00, 9.8it/s, loss=${i}]`);
  const stream = `rows: 1200\n\n${bars.join("\n")}\neval_loss = 0.4173\n`;
  const settled = `rows: 1200\n${bars[bars.length - 1]}\neval_loss = 0.4173`;
  const note =
    "\n\n(Each progress bar is shown in its last state only; full output saved to .unsloth_tool_output/abc.txt, every state on its own line.)";
  const earlier = `\nEarlier states about the request:\n[line 15] ${bars[12]}`;

  assert.equal(preferFullToolOutput(stream, `${settled}${note}`), stream);
  assert.equal(preferFullToolOutput(stream, `${settled}${note}${earlier}`), stream);
  assert.equal(
    preferFullToolOutput(stream, `Exit code 1:\n${settled}${note}\nHint: check disk`),
    `Exit code 1:\n${stream}\nHint: check disk`,
  );
  assert.equal(
    preferFullToolOutput(stream, `${settled}${note}\n${SENTENCE}`),
    `${stream.trimEnd()}\n\n${SENTENCE}`,
  );
  // Extra output past a capped live stream or a network refusal stays visible.
  const pastCap = `${settled}\nfinal metric = 99${note}`;
  assert.equal(preferFullToolOutput(stream, pastCap), `${stream.trimEnd()}\n\n${pastCap}`);
  const refused = `${settled}${note}\n[Unsloth network] Refused: example.com`;
  assert.equal(preferFullToolOutput(stream, refused), `${stream.trimEnd()}\n\n${refused}`);
});

test("a settled progress-bar result that was also truncated keeps the stream once", () => {
  const bars = Array.from({ length: 60 }, (_, i) => `${i}/59 [00:01<00:00, 9.8it/s]`);
  const logs = Array.from({ length: 40 }, (_, i) => `log line ${i}`);
  const stream = `rows: 1200\n\n${bars.join("\n")}\n${logs.join("\n")}\n`;
  const gap = "\n... [output omitted] ...\n";
  const note = "\n\n(Each progress bar is shown in its last state only.)";
  const result = `rows: 1200\n${bars[bars.length - 1]}\nlog line 0${gap}log line 39${note}${NOTICE}`;
  assert.equal(preferFullToolOutput(stream, result), stream);

  const timedOutCut = `rows: 1200\n${bars[bars.length - 1]}\nlog line 0${NOTICE}\n${SENTENCE}`;
  assert.equal(preferFullToolOutput(stream, timedOutCut), `${stream.trimEnd()}\n\n${SENTENCE}`);
});

test("an open escape before the redraw notice does not repeat the output", () => {
  const esc = String.fromCharCode(27);
  const bars = Array.from({ length: 60 }, (_, i) => `${i}/59 [00:01<00:00, 9.8it/s]`);
  const stream = `${bars.join("\n")}\n${esc}]0;running`;
  const note = "\n\n(Each progress bar is shown in its last state only.)";
  const result = `${bars[bars.length - 1]}\n${esc}]0;running${note}\n${SENTENCE}`;
  const card = preferSanitizedFullToolOutput(stream, result);
  assert.equal(card.split("59/59").length - 1, 1, JSON.stringify(card));
  assert.ok(card.endsWith(SENTENCE), JSON.stringify(card));
  const alsoCut = `${bars[bars.length - 1]}\n${esc}]0;running${note}${NOTICE}`;
  assert.equal(preferSanitizedFullToolOutput(stream, alsoCut), `${bars.join("\n")}\n`);
});
