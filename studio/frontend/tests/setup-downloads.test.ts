// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  downloadSize,
  readSetupDownload,
  type SetupDownload,
  setupDownloadProgress,
} from "../src/components/tauri/setup-downloads.ts";

const read = (...lines: string[]) => lines.reduce<SetupDownload[]>(readSetupDownload, []);

test("the page adds up what the installer reports", () => {
  const list = read(
    "[TAURI:DL] torch 528.9MiB",
    "[TAURI:DL] triton 235.4MiB",
    "[TAURI:DL] sympy 6.0MiB",
    "[TAURI:DL_DONE] triton",
  );
  const { total, done, largest } = setupDownloadProgress(list);
  assert.deepEqual(downloadSize(done, total), { done: "247", total: "808 MB" });
  assert.equal(largest?.name, "torch");
});

test("a download that starts again counts once", () => {
  const list = read("[TAURI:DL] torch 1.8GiB", "[TAURI:DL_DONE] torch", "[TAURI:DL] torch 1.8GiB");
  assert.equal(list.length, 1);
  const { total, done } = setupDownloadProgress(list);
  assert.deepEqual(downloadSize(done, total), { done: "0.0", total: "1.9 GB" });
});

test("other lines change nothing", () => {
  const list = read("[TAURI:DL] torch 1.8GiB");
  for (const line of ["[TAURI:STEP] Installing PyTorch", "[TAURI:DL] torch", "Downloading torch (1.8GiB)"]) {
    assert.equal(readSetupDownload(list, line), list);
  }
});
