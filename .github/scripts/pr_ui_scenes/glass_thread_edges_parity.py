"""Chat edges under glass, no wallpaper: the PR #24925 parity scene.

#24925 fades the thread under the header and composer with a cover in the page colour instead of a mask
(software compositing only). Nothing visible may change, so both sides photograph the same seeded chat at the
same scroll offset. `mechanism` (mask or cover) goes to a side file, not into the facts. `clear_desktop` puts
the Transparent look in its Windows Desktop state, where the page colour is see-through.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from pr_ui_scenes._common import Session, api_get, api_post
from pr_ui_scenes.glass_sidebar_parity import _material, _request
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat

THREAD = "uidiff-glass-edges-" + uuid.uuid4().hex[:8]
T0 = 1_790_000_000_000
LINE = (
    "The scheduler drains each buffer before the next commit, so the reader sees a stable layout. "
)
WIN = "() => { const r = document.documentElement; r.classList.add('tauri', 'client-windows'); r.setAttribute('data-glass-motion', ''); }"
FACTS = """() => {
  const box = (s) => { const e = document.querySelector(s); if (!e) return null; const r = e.getBoundingClientRect(); return [r.x, r.y, r.width, r.height].map(Math.round); };
  const r = document.documentElement;
  return { glass: r.getAttribute('data-glass'), clear: r.hasAttribute('data-glass-clear'), software: r.hasAttribute('data-glass-motion'),
    dark: r.classList.contains('dark'), thread: box('.aui-thread-viewport'), composer: box('.unsloth-composer-surface'),
    messages: document.querySelectorAll('[data-role]').length > 0 };
}"""
MECH = """() => { const v = document.querySelector('.aui-thread-viewport'), c = document.querySelector('.thread-glass-cover');
  return { mask: getComputedStyle(v).maskImage !== 'none', cover: !!c && getComputedStyle(c).display !== 'none' }; }"""


def _seed(session: Session) -> None:
    api_post(
        session,
        "/api/chat/threads",
        {
            "id": THREAD,
            "title": "Glass edges",
            "modelType": "base",
            "modelId": "unsloth/Qwen3-4B",
            "updatedAt": T0,
            "archived": False,
            "createdAt": T0,
        },
    )
    parent = None
    for i in range(12):
        mid, role = f"{THREAD}-{i}", "assistant" if i % 2 else "user"
        text = (
            f"Question {i // 2 + 1}: " + LINE
            if role == "user"
            else f"Answer {i // 2 + 1}. " + LINE * 9
        )
        _request(
            session,
            "PUT",
            f"/api/chat/threads/{THREAD}/messages/{mid}",
            json.dumps(
                {
                    "id": mid,
                    "threadId": THREAD,
                    "parentId": parent,
                    "role": role,
                    "content": [{"type": "text", "text": text}],
                    "createdAt": T0 + i * 1000,
                }
            ).encode(),
            "application/json",
        )
        parent = mid


def _theme(session: Session, theme: str) -> None:
    prefs = api_get(session, "/api/settings/personalization")
    prefs.setdefault("appearance", {})["theme"] = theme
    _request(
        session,
        "PUT",
        "/api/settings/personalization",
        json.dumps(prefs).encode(),
        "application/json",
    )


async def drive(
    session: Session, out_dir: Path, label: str, **_: object
) -> tuple[list[Path], dict]:
    facts, mech, shots = {}, {}, []
    _seed(session)
    for name, material, theme in (
        ("blurred_light", "blurred", "light"),
        ("blurred_dark", "blurred", "dark"),
        ("liquid3d_light", "liquid-3d", "light"),
        ("transparent_windows_light", "transparent", "light"),
    ):
        _material(session, material)
        _theme(session, theme)
        init = seed_init_script(
            type(
                "A",
                (),
                {"access_token": session.access_token, "refresh_token": session.refresh_token},
            )(),
            [],
            extra_local_storage = {
                "theme": theme,
                "unsloth_window_material": json.dumps(
                    {
                        "state": {
                            "material": material,
                            "style": material if material != "transparent" else "liquid-3d",
                        },
                        "version": 0,
                    }
                ),
            },
        )
        async with open_chat(
            f"{session.base_url}", init_scripts = [init], viewport = (1200, 800), headless = True
        ) as sp:
            page = sp.page
            await page.goto(f"{session.base_url}/chat?thread={THREAD}")
            await page.get_by_text("Answer 6.").first.wait_for(state = "visible", timeout = 60_000)
            await page.wait_for_function(
                "(d) => document.documentElement.classList.contains('dark') === d",
                arg = theme == "dark",
                timeout = 30_000,
            )
            if material == "transparent":
                await page.evaluate(WIN)
            await page.mouse.move(1195, 400)
            for _i in range(4):
                await page.evaluate(
                    "() => { const e = document.querySelector('.aui-thread-viewport'); e.style.scrollBehavior = 'auto'; e.scrollTop = Math.round((e.scrollHeight - e.clientHeight) / 2) + 110; }"
                )
                await page.wait_for_timeout(700)
            await page.evaluate(
                "() => document.querySelectorAll('[data-sonner-toaster]').forEach((e) => e.remove())"
            )
            await page.wait_for_timeout(1200)
            facts[name], mech[name] = await page.evaluate(FACTS), await page.evaluate(MECH)
            if not facts[name]["software"] or not facts[name]["messages"]:
                raise RuntimeError(f"{name}: not software compositing or no chat: {facts[name]}")
            path = out_dir / f"{label}_{name}.png"
            await page.screenshot(
                path = str(path), clip = {"x": 200, "y": 0, "width": 1000, "height": 800}
            )
            shots.append(path)
    (out_dir / f"{label}_mechanism.json").write_text(json.dumps(mech, indent = 1))
    _material(session, "solid")
    _theme(session, "light")
    return shots, facts
