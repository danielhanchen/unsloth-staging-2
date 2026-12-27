from pathlib import Path
from uuid import uuid4
import time
import re

from PIL import Image
from playwright.async_api import expect
from pr_ui_scenes._common import api_get, api_post
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


async def drive(session, out_dir, label, **kwargs):
    project_id = str(uuid4())
    now = int(time.time() * 1000)
    project = api_post(
        session,
        "/api/chat/projects",
        {
            "id": project_id,
            "name": "Billing API",
            "createdAt": now,
            "updatedAt": now,
            "instructions": "Use plain language for {{project_name}}.",
        },
    )
    folder = Path(project["sandboxPath"]).resolve()
    assert folder.is_relative_to(Path(__file__).resolve().parents[1])
    target = folder / "docs" / "instructions.md"
    target.parent.mkdir(exist_ok = True)
    init = seed_init_script(session, [])
    facts = {}
    shots = []
    async with open_chat(
        session.base_url,
        init_scripts = [init],
        viewport = (1400, 1050),
        video_dir = out_dir / "video",
        video_name = label,
    ) as sp:
        page = sp.page
        try:
            await page.emulate_media(reduced_motion = "reduce")
            await page.goto(session.base_url + "/projects", wait_until = "domcontentloaded")
            await (
                page.locator('[data-tour="projects-list"]')
                .get_by_role("button", name = "Project options", exact = True)
                .first.click()
            )
            await page.get_by_role("menuitem", name = re.compile("^Edit( project)?$")).click()
            panel = page.locator("[data-project-settings]").last
            await expect(panel.locator("input").first).to_have_value("Billing API")
            area = panel.locator('section[aria-label="Instructions"]')
            await expect(area.locator("textarea")).to_have_value(project["instructions"])
            switch = area.get_by_role("switch")
            facts["switch"] = await switch.count()
            if label == "AFTER":
                await switch.click()
                await area.locator("input").fill("docs/instructions.md")
                await area.get_by_role("button", name = "Save", exact = True).click()
                await expect(area.get_by_role("status")).to_contain_text(
                    "File missing", timeout = 15000
                )
                facts["fallback"] = api_get(
                    session, "/api/chat/agents-md?project_id=" + project_id
                )["projectInstructions"]
                assert facts["fallback"] == "Use plain language for Billing API."
            else:
                assert facts["switch"] == 0
            await page.evaluate("document.fonts.ready")
            await page.evaluate("""async () => {
                await Promise.allSettled(document.getAnimations()
                    .filter(a => a.effect.getComputedTiming().endTime < Infinity)
                    .map(a => a.finished))
            }""")
            await area.screenshot(animations = "disabled")
            for state in ("missing", "ready"):
                if state == "ready":
                    target.write_text("Test {{project_name}} before release.", encoding = "utf-8")
                    await page.evaluate("window.dispatchEvent(new Event('focus'))")
                    if label == "AFTER":
                        await expect(area.get_by_role("status")).to_contain_text(
                            "latest file contents"
                        )
                shot = out_dir / (state + ".png")
                for attempt in range(4):
                    box = await area.bounding_box()
                    await area.screenshot(path = str(shot), animations = "disabled")
                    if box == await area.bounding_box():
                        break
                else:
                    raise AssertionError("Instructions panel still moving")
                with Image.open(shot) as img:
                    color = max(img.convert("RGB").getcolors(img.width * img.height))[1]
                    canvas = Image.new("RGB", (img.width + 32, max(376, img.height + 32)), color)
                    canvas.paste(img, (16, 16))
                    canvas.save(shot)
                shots.append(shot)
            facts["resolved"] = api_get(
                session, "/api/chat/agents-md?project_id=" + project_id
            ).get("projectInstructions")
            if label == "AFTER":
                assert facts["resolved"] == "Test Billing API before release."
                async with page.expect_response(
                    lambda r: r.request.method == "PATCH"
                    and r.url.endswith("/projects/" + project_id)
                ) as changed:
                    await switch.click()
                assert (await (await changed.value).json())["instructionsFile"] is None
        except Exception:
            await page.screenshot(path = str(out_dir / "debug.png"))
            raise
    return shots, facts
