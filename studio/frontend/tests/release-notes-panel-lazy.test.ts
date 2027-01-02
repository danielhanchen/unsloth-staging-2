// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as updateNotesLayout from "../src/components/update/update-notes-layout.ts";
import { onceLoader } from "../src/lib/once-loader.ts";
import { jsxRuntime, open, type Props, react } from "./helpers/component-view.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();

const { resolveReleaseBodyLinks } = await import(
  "../src/lib/release-body-links.ts"
);
const { releaseNotesPreview } = await import(
  "../src/lib/release-notes-preview.ts"
);

const PANEL_URL = new URL(
  "../src/components/update/release-notes-panel.tsx",
  import.meta.url,
);

type ReleaseNotesHookResult = {
  state: "idle" | "loading" | "ready" | "error";
  notes: {
    version: string;
    markdown: string | null;
    heading: string | null;
    tag: string | null;
    htmlUrl: string | null;
    matched: boolean;
    truncated: boolean;
    source: string | null;
    releaseNotesUrl: string | null;
    error: string | null;
  } | null;
  retry: () => void;
};

function deferred(): { promise: Promise<void>; resolve: () => void } {
  let resolve!: () => void;
  const promise = new Promise<void>((res) => {
    resolve = res;
  });
  return { promise, resolve };
}

function createHarness(options: {
  notesResult: () => ReleaseNotesHookResult;
  gate?: Promise<void>;
  onLinksImport?: () => { resolveReleaseBodyLinks: typeof resolveReleaseBodyLinks };
}) {
  const MarkdownPreview = ({ markdown }: Props) => ({
    type: "MarkdownPreviewStub",
    props: { markdown },
  });
  const stubs: Record<string, unknown> = {
    react,
    "react/jsx-runtime": jsxRuntime,
    "@/components/update/update-notes-layout": updateNotesLayout,
    "@/hooks/use-release-notes": {
      useReleaseNotes: () => options.notesResult(),
    },
    "@/i18n": {
      useT: () => (key: string) => key,
    },
    "@/lib/once-loader": {
      onceLoader: <T,>(load: () => Promise<T>) =>
        onceLoader(options.gate ? () => options.gate!.then(load) : load),
    },
    "@/lib/open-link": { openLink: () => false },
    "@/components/markdown/markdown-preview": { MarkdownPreview },
    "@/lib/release-notes-preview": { releaseNotesPreview },
  };
  Object.defineProperty(stubs, "@/lib/release-body-links", {
    enumerable: true,
    configurable: true,
    get: () =>
      options.onLinksImport
        ? options.onLinksImport()
        : { resolveReleaseBodyLinks },
  });

  const { ReleaseNotesPanel } = loadWithStubs<{
    ReleaseNotesPanel: (props: Props) => unknown;
  }>(PANEL_URL, stubs);

  return { ReleaseNotesPanel };
}

function matchedNotes(markdown: string): ReleaseNotesHookResult {
  return {
    state: "ready",
    notes: {
      version: "2027.1.2",
      markdown,
      heading: "2027.1.2",
      tag: "v2027.1.2",
      htmlUrl: "https://github.com/unslothai/unsloth/releases/tag/v2027.1.2",
      matched: true,
      truncated: false,
      source: "github",
      releaseNotesUrl: "https://unsloth.ai/docs/new/changelog",
      error: null,
    },
    retry() {},
  };
}

function allText(nodes: Array<{ props: Props }>): string {
  const walk = (node: unknown): string => {
    if (typeof node === "string") return node;
    if (Array.isArray(node)) return node.map(walk).join(" ");
    if (node && typeof node === "object" && "props" in node) {
      return walk((node as { props: Props }).props.children);
    }
    return "";
  };
  return nodes.map(walk).join(" ");
}

test("collapsed panel waits for lazy text helpers and resolves relative links once loaded", async () => {
  const gate = deferred();
  const { ReleaseNotesPanel } = createHarness({
    notesResult: () => matchedNotes("- Added [docs](docs/guide.md) support."),
    gate: gate.promise,
  });

  const view = open(ReleaseNotesPanel, () => ({
    version: "2027.1.2",
    open: false,
  }));
  await view.settle();
  assert.equal(view.find("div", { "data-testid": "update-release-notes-panel" }).length, 0);

  gate.resolve();
  await view.settle();
  assert.equal(view.find("ul", { "data-testid": "update-release-notes-summary" }).length, 1);
  const anchors = view.find("a");
  assert.equal(anchors.length, 1);
  assert.equal(
    anchors[0].props.href,
    "https://github.com/unslothai/unsloth/blob/main/docs/guide.md",
  );
  view.close();
});

test("open panel shows loading while text helpers load, then renders expanded markdown", async () => {
  const gate = deferred();
  const { ReleaseNotesPanel } = createHarness({
    notesResult: () => matchedNotes("- See [guide](docs/a.md)."),
    gate: gate.promise,
  });

  const view = open(ReleaseNotesPanel, () => ({
    version: "2027.1.2",
    open: true,
  }));
  await view.settle();
  assert.match(allText(view.find("p")), /updateNotes\.loadingNotes/);
  assert.doesNotMatch(allText(view.find("p")), /updateNotes\.noNotes/);

  gate.resolve();
  await view.settle();
  const rendered = view.find("MarkdownPreviewStub");
  assert.equal(rendered.length, 1);
  assert.equal(
    rendered[0].props.markdown,
    "- See [guide](https://github.com/unslothai/unsloth/blob/main/docs/a.md).",
  );
  view.close();
});

test("failed text helpers hide the collapsed card, offer reload when open, and retry on remount", async () => {
  let attempts = 0;
  const { ReleaseNotesPanel } = createHarness({
    notesResult: () => matchedNotes("- Fixed startup bundle."),
    onLinksImport: () => {
      attempts += 1;
      if (attempts === 1) throw new Error("chunk 404");
      return { resolveReleaseBodyLinks };
    },
  });

  let isOpen = false;
  const view = open(ReleaseNotesPanel, () => ({
    version: "2027.1.2",
    open: isOpen,
  }));
  await view.settle();
  assert.equal(view.find("div", { "data-testid": "update-release-notes-panel" }).length, 0);

  let reloaded = 0;
  const hadWindow = "window" in globalThis;
  const prevWindow = (globalThis as { window?: unknown }).window;
  (globalThis as { window?: unknown }).window = {
    location: { reload: () => { reloaded += 1; } },
  };
  try {
    isOpen = true;
    await view.settle();
    assert.match(allText(view.find("p")), /updateNotes\.loadFailed/);
    const retryBtn = view.find("button", { "data-testid": "update-release-notes-retry" });
    assert.equal(retryBtn.length, 1);
    assert.match(allText(retryBtn), /settings\.dialog\.panelReload/);
    retryBtn[0].props.onClick();
    assert.equal(reloaded, 1);
  } finally {
    if (hadWindow) {
      (globalThis as { window?: unknown }).window = prevWindow;
    } else {
      delete (globalThis as { window?: unknown }).window;
    }
  }
  view.close();

  const remounted = open(ReleaseNotesPanel, () => ({
    version: "2027.1.2",
    open: true,
  }));
  await remounted.settle();
  assert.equal(attempts, 2);
  assert.equal(remounted.find("MarkdownPreviewStub").length, 1);
  remounted.close();
});

test("unmatched notes and API errors are not masked when lazy text helpers fail", async () => {
  let retried = 0;
  let result: ReleaseNotesHookResult = {
    state: "ready",
    notes: {
      version: "2027.1.2",
      markdown: null,
      heading: null,
      tag: "v2027.1.2",
      htmlUrl: null,
      matched: false,
      truncated: false,
      source: null,
      releaseNotesUrl: "https://unsloth.ai/docs/new/changelog",
      error: null,
    },
    retry: () => { retried += 1; },
  };
  const { ReleaseNotesPanel } = createHarness({
    notesResult: () => result,
    onLinksImport: () => {
      throw new Error("chunk 404");
    },
  });

  const view = open(ReleaseNotesPanel, () => ({
    version: "2027.1.2",
    open: true,
  }));
  await view.settle();
  assert.match(allText(view.find("p")), /updateNotes\.noNotesFor/);

  result = { ...result, state: "error", notes: null };
  await view.settle();
  assert.match(allText(view.find("p")), /updateNotes\.loadFailed/);
  const retryBtn = view.find("button", { "data-testid": "update-release-notes-retry" });
  assert.match(allText(retryBtn), /updateNotes\.retry/);
  retryBtn[0].props.onClick();
  assert.equal(retried, 1);
  view.close();
});
