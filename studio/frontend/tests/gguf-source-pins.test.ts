// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import ts from "./helpers/typescript.mjs";
import {
  pinKey,
  pinnedQuantEntries,
} from "../src/features/model-picker/components/model-selector/pinned-models.ts";
import {
  ggufVariantsMatchForPicker,
  modelIdsMatchForPicker,
} from "../src/features/model-picker/components/model-selector/row-identity.ts";

const source = readFileSync(
  new URL(
    "../src/features/model-picker/components/model-selector/reconcile-gguf-pins.ts",
    import.meta.url,
  ),
  "utf8",
);
const declaration = source
  .slice(source.indexOf("async function hasRunnableNonGgufCopy"))
  .replace("export ", "");
const compile = new Function(
  "listCachedGguf",
  "fetchCachedGgufInventory",
  "fetchCachedModelsInventory",
  "listGgufVariants",
  "pinnedQuantEntries",
  "usePinnedModelsStore",
  "modelIdsMatchForPicker",
  "ggufVariantsMatchForPicker",
  ts.transpileModule(declaration, {
    compilerOptions: { target: ts.ScriptTarget.ES2020 },
  }).outputText + "; return reconcileGgufPinsAfterDelete;",
);

for (const requested of ["Org/Model", "org/model"]) {
  for (const remaining of [
    "anonymous",
    "anonymous-partial-inventory",
    "duplicate",
    "absent",
    "partial",
    "unavailable",
    "unconfirmed-absent",
    "unconfirmed-partial",
    "lowercase-quant",
    "other-quant",
    "legacy-confirmation",
    "non-gguf-survivor",
  ]) {
    test(`GGUF pins after deleting ${requested}: ${remaining}`, async () => {
      const original = ["Org/Model", pinKey("Org/Model", "Q8_0")];
      let pinned = [...original];
      let variantCalls = 0;
      const inventory = async () => {
        if (remaining === "unavailable") throw new Error("scan unavailable");
        return {
          cached: remaining.endsWith("absent")
            ? []
            : [
                {
                  repo_id: "org/model",
                  partial:
                    remaining.endsWith("partial") ||
                    remaining === "anonymous-partial-inventory",
                },
              ],
          scan_confirmed:
            remaining === "legacy-confirmation"
              ? undefined
              : !remaining.startsWith("unconfirmed"),
        };
      };
      const modelsInventory = async () => ({
        cached:
          remaining === "non-gguf-survivor"
            ? [
                {
                  repo_id: "org/model",
                  model_format: "safetensors",
                  partial: false,
                  capabilities: { can_chat: true },
                },
              ]
            : [],
        scan_confirmed: true,
      });
      const run = compile(
        async () => (await inventory()).cached,
        inventory,
        modelsInventory,
        async () => {
          variantCalls += 1;
          return {
            variants: [
              {
                quant:
                  remaining === "lowercase-quant"
                    ? "q8_0"
                    : remaining === "other-quant"
                      ? "Q6_K"
                      : "Q8_0",
                downloaded:
                  !remaining.startsWith("anonymous") &&
                  !remaining.endsWith("partial") &&
                  remaining !== "non-gguf-survivor",
              },
            ],
          };
        },
        pinnedQuantEntries,
        {
          getState: () => ({
            pinned,
            togglePinned: (repo: string, quant?: string) => {
              pinned = pinned.filter((p) => p !== pinKey(repo, quant));
            },
          }),
        },
        modelIdsMatchForPicker,
        ggufVariantsMatchForPicker,
      );
      await run(
        requested,
        remaining === "non-gguf-survivor" ? "hf_fixture_token" : undefined,
      );
      const expected =
        remaining === "absent" ||
        remaining === "partial" ||
        remaining === "anonymous-partial-inventory"
          ? []
          : remaining === "other-quant" || remaining === "non-gguf-survivor"
            ? ["Org/Model"]
            : original;
      assert.deepEqual(pinned, expected);
      if (remaining.startsWith("unconfirmed")) assert.equal(variantCalls, 0);
    });
  }
}

// The build's name was Q4_K_M before it got its longer one.
for (const [deleted, kept] of [["UD-Q4_K_L", true], ["Q4_K_M", false], [undefined, true]] as const) {
  test(`a star saved as Q4_K_M ${kept ? "stays" : "goes"} after deleting ${deleted ?? "a copy"}`, async () => {
    let pinned = [pinKey("Org/Model", "Q4_K_M")];
    const inventory = async () => ({ cached: [{ repo_id: "Org/Model" }] });
    const reconcile = compile(
      inventory,
      inventory,
      inventory,
      async () => ({
        variants: [
          {
            quant: "Q4_K_M-Paired/model-Q4_K_M-Paired",
            legacy_quant: "Q4_K_M",
            downloaded: true,
            partial: false,
          },
        ],
      }),
      pinnedQuantEntries,
      {
        getState: () => ({
          pinned,
          togglePinned: (repo: string, quant?: string) => {
            pinned = pinned.filter((key) => key !== pinKey(repo, quant));
          },
        }),
      },
      modelIdsMatchForPicker,
      ggufVariantsMatchForPicker,
    );
    await reconcile("Org/Model", undefined, deleted);
    assert.equal(pinned.length, kept ? 1 : 0);
  });
}
