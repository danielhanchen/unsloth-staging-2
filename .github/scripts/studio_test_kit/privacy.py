"""Keep this machine out of the pictures: its name and the folders it works in.

Since unsloth #24570 (2026-12-22) Studio shows the computer's name and the project under the chat bar. On our
servers that name is the private network address (`ip-10-...`), and the settings pages show folder paths, so
every second picture of a pull request had to be blurred, cropped or taken again by hand.

  studio_env(env)        what a Studio is started with: `UNSLOTH_STUDIO_DEVICE_NAME`, Studio's own setting for
                         that name, so the page never holds the real one. A name set by the caller stays.
  cover_screenshots()    Playwright's page / locator / element `.screenshot()` swaps what is left (folder paths,
                         the name on an older Studio) for a neutral text while the picture is taken, then puts
                         the page back. A page that shows nothing private is not written to at all.

What a scene reads from the page is never changed, only the picture. `STUDIO_SHOTS_RAW=1` turns the swap off.
Not covered: text drawn on a canvas, text inside an editable field of the page (`contenteditable`), and videos
(the name is still hidden there, by the setting).
"""

from __future__ import annotations

import asyncio
import functools
import getpass
import os
import re
import socket
import sys
from pathlib import Path

DEVICE_ENV = "UNSLOTH_STUDIO_DEVICE_NAME"
DEVICE_NAME = "my-computer"
RAW_ENV = "STUDIO_SHOTS_RAW"
COVER_TIMEOUT_S = 5.0  # a frozen page: the picture then fails by its own time limit, as before
_PLAIN_USERS = {"", "root", "user", "ubuntu", "runner", "unsloth", "admin"}  # says nothing about us


def studio_env(env = None) -> dict:
    """`env` (default: this process's) with a neutral computer name, unless one is set already."""
    env = dict(os.environ if env is None else env)
    if not env.get(DEVICE_ENV):
        env[DEVICE_ENV] = DEVICE_NAME
    return env


def rules(
    host = None,
    workspace = None,
    home = None,
    user = None,
) -> list[list[str]]:
    """[pattern, replacement] pairs in the order they apply. JavaScript syntax (COVER_JS)."""
    host = socket.gethostname() if host is None else host
    workspace = os.environ.get("WORKSPACE", "") if workspace is None else workspace
    home = str(Path.home()) if home is None else home
    if user is None:
        try:
            user = getpass.getuser()
        except (KeyError, OSError):
            user = ""
    end = r"(?![\w.-])"
    seg = r"[^/\s\"'<>]+"
    out = []
    roots = [r"/mnt/disks/unslothai/" + seg + r"/workspace_\d+" + end]
    if len(Path(workspace).parts) > 2:
        roots.insert(0, re.escape(workspace.rstrip("/")) + end)
    for r in roots:  # the two installs of a before / after run read the same
        out.append(
            [r + r"/outputs/ui_diff_" + seg + r"/home_(?:before|after)" + end, "/home/user/studio"]
        )
        out.append([r, "/home/user/project"])
    out.append([r"/mnt/disks/unslothai/" + seg, "/home/user"])
    out.append([r"/mnt/disks/unslothai" + end, "/home"])
    if len(Path(home).parts) > 2:
        out.append([re.escape(home.rstrip("/")) + end, "/home/user"])
    out.append([r"(?<![\w-])workspace_\d+" + end, "project"])  # a shortened path, a breadcrumb
    if user not in _PLAIN_USERS:
        out.append([r"(^|[\\/])" + re.escape(user) + r"(?=[\\/]|$)", "$1user"])
    aws = re.fullmatch(r"ip-(\d+)-(\d+)-(\d+)-(\d+)", host.split(".")[0])
    names = {host, host.split(".")[0]} - {"", "localhost", DEVICE_NAME}
    for n in sorted((n for n in names if len(n) > 3), key = len, reverse = True):
        out.append(
            [r"(?<![\w-])" + re.escape(n) + r"(?:(?:\.[\w-]+)+\.internal)?(?![\w-])", DEVICE_NAME]
        )
    if aws:
        out.append([r"(?<![\d.])" + r"\.".join(aws.groups()) + r"(?![\d.]*\d)", "192.168.1.10"])
    return out


# Returns [swapped, still visible]. What was swapped is kept on the window for UNCOVER_JS.
COVER_JS = r"""(rules) => {
  const list = rules.map(([s, r]) => [new RegExp(s, 'g'), r]);
  const sub = (t) => { for (const [re, r] of list) t = t.replace(re, r); return t; };
  const undo = window.__shotCover || (window.__shotCover = []);
  const set = (node, prop, from) => {
    if (!from) return;
    const to = sub(from);
    if (to === from) return;
    const caret = prop === 'value' && node === node.ownerDocument.activeElement
      ? [node.selectionStart, node.selectionEnd] : null;
    node[prop] = to;
    undo.push([node, prop, from, to, caret]);
  };
  let left = 0;
  const roots = [document];
  while (roots.length) {
    const walk = document.createTreeWalker(roots.pop(), NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
    for (let n = walk.nextNode(); n; n = walk.nextNode()) {
      if (n.nodeType === Node.TEXT_NODE) {
        const p = n.parentElement;
        if (p && (p.tagName === 'SCRIPT' || p.tagName === 'STYLE' || p.tagName === 'TEXTAREA')) continue;
        if (p && p.isContentEditable) { if (sub(n.data) !== n.data) left++; continue; }  // an editor reads its DOM
        set(n, 'data', n.data);
      } else {
        if (n.shadowRoot) roots.push(n.shadowRoot);
        if (n.tagName === 'TEXTAREA' || (n.tagName === 'INPUT' && /^(text|search|url|tel)$/.test(n.type))) {
          set(n, 'value', n.value);
          set(n, 'placeholder', n.placeholder);
        }
      }
    }
  }
  return [undo.length, left];
}"""

# Only what still holds our text: anything the page wrote meanwhile stays.
UNCOVER_JS = r"""() => {
  for (const [node, prop, from, to, caret] of (window.__shotCover || []).reverse()) {
    if (node[prop] !== to) continue;
    node[prop] = from;
    if (caret && caret[0] !== null) { try { node.setSelectionRange(caret[0], caret[1]); } catch (e) {} }
  }
  delete window.__shotCover;
}"""


def _off() -> bool:
    return os.environ.get(RAW_ENV, "0") not in ("", "0")


_told = False


def _tell(res) -> None:
    global _told
    if res and res[1] and not _told:
        _told = True
        print(
            f"[privacy] {res[1]} editable text(s) of the page still show this machine's name or folders; "
            "look at the picture before you publish it",
            file = sys.stderr,
            flush = True,
        )


async def cover(page) -> None:
    """Swap the private texts of every frame. Never raises: a picture without it is better than none."""
    for f in page.frames:
        try:
            _tell(await asyncio.wait_for(f.evaluate(COVER_JS, rules()), COVER_TIMEOUT_S))
        except Exception:  # noqa: BLE001 - a closed page, a frame that went away, a frozen page
            pass


async def uncover(page) -> None:
    for f in page.frames:
        try:
            await asyncio.wait_for(f.evaluate(UNCOVER_JS), COVER_TIMEOUT_S)
        except Exception:  # noqa: BLE001
            pass


def _sync(page, js, *arg) -> None:
    for f in page.frames:
        try:
            _tell(f.evaluate(js, *arg))
        except Exception:  # noqa: BLE001
            pass


async def _page_async(obj):
    if hasattr(obj, "owner_frame"):
        f = await obj.owner_frame()
        return f.page if f else None
    return getattr(obj, "page", obj)


def _page_sync(obj):
    if hasattr(obj, "owner_frame"):
        f = obj.owner_frame()
        return f.page if f else None
    return getattr(obj, "page", obj)


def _wrap(cls, is_async: bool) -> None:
    orig = cls.screenshot
    if getattr(orig, "_covers", False):
        return
    if is_async:

        @functools.wraps(orig)
        async def screenshot(self, *a, **k):
            if _off():
                return await orig(self, *a, **k)
            page = await _page_async(self)
            if page is None:
                return await orig(self, *a, **k)
            await cover(page)
            try:
                return await orig(self, *a, **k)
            finally:
                await uncover(page)
    else:

        @functools.wraps(orig)
        def screenshot(self, *a, **k):
            page = None if _off() else _page_sync(self)
            if page is None:
                return orig(self, *a, **k)
            _sync(page, COVER_JS, rules())
            try:
                return orig(self, *a, **k)
            finally:
                _sync(page, UNCOVER_JS)

    screenshot._covers = True
    cls.screenshot = screenshot


def cover_screenshots() -> bool:
    """Every later `.screenshot()` of this process covers what is private. False without Playwright."""
    try:
        from playwright import async_api, sync_api
    except ImportError:
        return False
    for mod, is_async in ((async_api, True), (sync_api, False)):
        for name in ("Page", "Locator", "ElementHandle"):
            _wrap(getattr(mod, name), is_async)
    return True
