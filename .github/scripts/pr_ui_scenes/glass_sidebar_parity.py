"""Glass sidebar over an image wallpaper, per material: the PR #24499 parity scene.

#24499 paints the sidebar's blur from a still copy of its backdrop instead of a live
backdrop-filter. The claim is that nothing visible changes, so both sides photograph the
sidebar crop under each glass material over a hard test wallpaper (white stripes and a black
bar across the sidebar's right edge, where an unmirrored copy differs most) and the facts are
things that must not move. Whether the copy engaged is reported separately (`static_engaged`
per side is NOT a parity fact: it is the mechanism, not the look).

`frame=True` (#24513) puts the sidebar in the Desktop app's pinned title-bar layout (Windows, Linux), where the
glass is the frame's 100vw ::before masked to the column and the title strip, and shoots the column, the strip
and the inner corner.
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

from pr_ui_scenes._common import Session
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat

WALLPAPER = Path(
    os.environ.get("UIPERF_WALLPAPER")
    or Path(os.environ.get("WORKSPACE", ".")) / "outputs/ui_perf_hunt/test_wallpaper.png"
)
MATERIALS = ("liquid-3d", "frosted", "blurred")


def _request(
    session: Session, method: str, path: str, body: bytes | None, ctype: str | None
) -> None:
    headers = {"Authorization": f"Bearer {session.access_token}"}
    if ctype:
        headers["Content-Type"] = ctype
    req = urllib.request.Request(
        f"{session.base_url}{path}", data = body, method = method, headers = headers
    )
    with urllib.request.urlopen(req, timeout = 60) as r:
        r.read()


def _material(session: Session, material: str) -> None:
    style = material if material != "solid" else "liquid-3d"
    _request(
        session,
        "PUT",
        "/api/settings/client-preferences",
        json.dumps({"material": {"material": material, "style": style}}).encode(),
        "application/json",
    )


FRAME = r"""
() => { document.documentElement.style.setProperty('--studio-custom-titlebar-height', '34px');
  document.querySelector('[data-slot="sidebar-container"]').setAttribute('data-windows-glass-frame', 'true'); }
"""

FACTS = r"""
() => {
  const host = document.querySelector('[data-slot="sidebar-inner"]');
  const wp = document.querySelector('.chat-wallpaper');
  const cs = host && getComputedStyle(host);
  return {
    glass: document.documentElement.getAttribute('data-glass'),
    wallpaper_ready: !!(wp && wp.hasAttribute('data-ready')),
    wallpaper_is_image: !!(wp && !wp.hasAttribute('data-glass-backdrop')),
    sidebar_tint: cs && cs.backgroundColor,
    sidebar_grain_or_sheen: cs && cs.backgroundImage.slice(0, 60),
    sidebar_width: host && Math.round(host.getBoundingClientRect().width),
    nav_items: document.querySelectorAll('[data-slot="sidebar-menu-button"]').length,
    frame_tint: (() => { const f = document.querySelector('[data-windows-glass-frame]'); return f ? getComputedStyle(f, '::before').backgroundColor : null; })(),
    frame_box: (() => { const f = document.querySelector('[data-windows-glass-frame]'); if (!f) return null; const b = getComputedStyle(f, '::before'); return [b.content, b.width, b.height]; })(),
  };
}
"""


async def drive(
    session: Session,
    out_dir: Path,
    label: str,
    frame: bool = False,
    **_: object,
) -> tuple[list[Path], dict]:
    facts: dict = {}
    shots: list[Path] = []
    if not WALLPAPER.exists():
        from ui_perf_hunt.make_test_wallpaper import make
        make(WALLPAPER)
    _request(
        session, "PUT", "/api/settings/chat-background/image", WALLPAPER.read_bytes(), "image/png"
    )
    try:
        for material in MATERIALS:
            _material(session, material)
            init = seed_init_script(
                type(
                    "A",
                    (),
                    {"access_token": session.access_token, "refresh_token": session.refresh_token},
                )(),
                [],
                extra_local_storage = {
                    "unsloth_window_material": json.dumps(
                        {"state": {"material": material, "style": material}, "version": 0}
                    ),
                },
            )
            async with open_chat(
                session.base_url, init_scripts = [init], viewport = (1500, 1000), headless = True
            ) as sp:
                page = sp.page
                await page.wait_for_function(
                    "(m) => document.documentElement.getAttribute('data-glass') === m"
                    " && !!document.querySelector('.chat-wallpaper[data-ready]:not([data-glass-backdrop])')",
                    arg = material,
                    timeout = 60_000,
                )
                if frame:
                    await page.evaluate(FRAME)
                await page.mouse.move(1400, 900)
                await page.wait_for_timeout(2500)
                facts[material] = await page.evaluate(FACTS)
                engaged = await page.evaluate(
                    "() => !!document.querySelector('[data-glass-static]')"
                )
                (out_dir / f"{label}_{material}_engaged.json").write_text(
                    json.dumps({"static_engaged": engaged})
                )
                path = out_dir / f"{label}_{material}_{'frame' if frame else 'sidebar'}.png"
                clip = {"x": 0, "y": 0, "width": 700 if frame else 300, "height": 1000}
                await page.screenshot(path = str(path), clip = clip)
                shots.append(path)
    finally:
        try:
            _request(session, "DELETE", "/api/settings/chat-background", None, None)
            _material(session, "solid")
        except Exception:  # noqa: BLE001 - cleanup only
            pass
    return shots, facts
