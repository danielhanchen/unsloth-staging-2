// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { readIncompleteInfo } from "./continuation.ts";

type StoredTurn = { role?: unknown; content?: unknown; metadata?: unknown };

const LIVE_RUN = new Set<unknown>(["queued", "running", "cancelling"]);

const hasText = (content: unknown): boolean =>
  typeof content === "string"
    ? content.trim().length > 0
    : Array.isArray(content) &&
      content.some((part) => part?.type === "text" && typeof part.text === "string" && part.text.trim());

/** Stopped, cut off, failed or still being written, by the marks Chat itself saves. */
export function isUnfinishedAnswer(message: StoredTurn): boolean {
  if (message.role !== "assistant" || !message.metadata) return false;
  const custom = message.metadata as Record<string, unknown>;
  const incomplete = readIncompleteInfo({ custom });
  // `quote_cut` is only a guess: the model did end its turn.
  if (incomplete && incomplete.reason !== "quote_cut") {
    return !(incomplete.edited && hasText(message.content));
  }
  if (LIVE_RUN.has(custom.generationStatus)) return true;
  // The server finished it with no tab open: the saved text stops where the tab closed.
  if (
    typeof custom.generationRunId === "string" &&
    custom.generationStatus === "completed" &&
    custom.generationSettled !== true
  ) {
    return true;
  }
  // Until a research run completes, its message is a status line, not a report.
  return custom.researchStatus !== undefined && custom.researchStatus !== "completed";
}

/**
 * Training rows only: a cut answer would teach the model to stop there. Its question goes too, or it
 * would join the next one, unless the same question also has a finished answer.
 */
export function withoutUnfinishedAnswers<M extends StoredTurn>(
  messages: M[],
): { messages: M[]; unfinished: number } {
  const kept: M[] = [];
  let unfinished = 0;
  let exchange: M[] = [];
  const closeExchange = () => {
    const finished = exchange.filter((message) => !isUnfinishedAnswer(message));
    const removed = exchange.length - finished.length;
    unfinished += removed;
    const answered = removed === 0 || finished.some(({ role }) => role === "assistant");
    kept.push(...(answered ? finished : finished.filter(({ role }) => role === "system")));
    exchange = [];
  };
  let previousRole: unknown;
  for (const message of messages) {
    if (message.role === "user" && previousRole === "assistant") closeExchange();
    if (message.role !== "system") previousRole = message.role;
    exchange.push(message);
  }
  closeExchange();
  return { messages: kept, unfinished };
}

export function unfinishedAnswersNote(count: number): string {
  return `${count} unfinished answer${count === 1 ? "" : "s"} left out`;
}
