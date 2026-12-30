// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface SetupDownload {
  name: string;
  bytes: number;
  done: boolean;
}

const UNIT: Record<string, number> = { B: 1, KiB: 1024, MiB: 1024 ** 2, GiB: 1024 ** 3 };

/** Reads one installer line: `[TAURI:DL] torch 1.8GiB` or `[TAURI:DL_DONE] torch`. */
export function readSetupDownload(list: SetupDownload[], line: string): SetupDownload[] {
  const started = line.match(/^\[TAURI:DL\] (\S+) ([\d.]+)(B|KiB|MiB|GiB)$/);
  if (started) {
    const [, name, size, unit] = started;
    const next = { name, bytes: Number(size) * UNIT[unit], done: false };
    return [...list.filter((item) => item.name !== name), next];
  }
  const finished = line.match(/^\[TAURI:DL_DONE\] (\S+)$/);
  if (!finished) return list;
  return list.map((item) => (item.name === finished[1] ? { ...item, done: true } : item));
}

export function setupDownloadProgress(list: SetupDownload[]) {
  let total = 0;
  let done = 0;
  let largest: SetupDownload | null = null;
  for (const item of list) {
    total += item.bytes;
    if (item.done) done += item.bytes;
    else if (!largest || item.bytes > largest.bytes) largest = item;
  }
  return { total, done, largest };
}

/** Both numbers in the unit of the total: 1.7 of 2.9 GB. */
export function downloadSize(done: number, total: number) {
  const [unit, size, digits] = total >= 1e9 ? (["GB", 1e9, 1] as const) : (["MB", 1e6, 0] as const);
  return { done: (done / size).toFixed(digits), total: `${(total / size).toFixed(digits)} ${unit}` };
}
