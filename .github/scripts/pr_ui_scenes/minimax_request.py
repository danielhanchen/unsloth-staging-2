import json
import os
from pathlib import Path

from studio_test_kit.auth import StudioAuth, seed_init_script
from studio_test_kit.ui import open_chat


async def drive(session, out_dir, label, **kwargs):
    root = Path(os.environ["WORKSPACE"]) / "outputs"
    before = label == "BEFORE"
    name = "unsloth" if before else "wt_r18505"
    entry = json.loads((root / f"monitor18505_{name}.json").read_text())
    assert entry["stop_reason"] == ("stop" if before else "tool_calls")
    assert ("]<]minimax[>[" in entry["reply"]) == before
    snap = dict(
        entries = [entry],
        status = "idle",
        active_model = None,
        active_requests = 0,
        logging_enabled = True,
        server_time = entry["finished_at"] + 1,
    )
    init = seed_init_script(
        StudioAuth(session.access_token, session.refresh_token, session.base_url), []
    )
    async with open_chat(session.base_url, init_scripts = [init], viewport = (1540, 1450)) as sp:
        page = sp.page
        await page.route("**/api/inference/monitor", lambda route: route.fulfill(json = snap))
        await page.route("**/api/inference/monitor/*", lambda route: route.fulfill(json = entry))
        await page.goto(session.base_url + "/api-monitor", wait_until = "domcontentloaded")
        row = page.locator("button[data-entry-id]")
        await row.click(timeout = 40000)
        header = page.get_by_role("heading", name = "Reply", exact = True)
        panel = header.locator("../../..")
        await header.scroll_into_view_if_needed()
        await page.get_by_text(entry["stop_reason"], exact = True).first.wait_for()
        reply = await panel.locator("pre").last.inner_text()
        assert reply.strip() == entry["reply"], reply
        dest = out_dir / "request.png"
        from PIL import Image

        body = panel.locator("pre").last
        await body.evaluate("el => el.scrollIntoView({block:'center', behavior:'instant'})")
        top = await panel.get_by_role("heading", name = "Tokens", exact = True).bounding_box()
        bottom = await body.bounding_box()
        assert top["y"] > 10 and bottom["y"] + bottom["height"] < 1440, (top, bottom)
        clip = dict(
            x = top["x"] - 10,
            y = top["y"] - 10,
            width = top["width"] + 20,
            height = bottom["y"] + bottom["height"] - top["y"] + 20,
        )
        await page.screenshot(path = str(dest), clip = clip, animations = "disabled")
        with Image.open(dest) as shot:
            assert shot.height <= 520
            canvas = Image.new("RGB", (shot.width, 520), "white")
            canvas.paste(shot)
        canvas.save(dest)
        return [dest], {"stop_reason": entry["stop_reason"], "reply": reply}
