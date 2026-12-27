import json
import os
import time
import uuid
from pathlib import Path

from playwright.async_api import async_playwright
from studio_test_kit.auth import seed_init_script


async def drive(session, out_dir, label, **kwargs):
    fixture = (
        Path(os.environ["WORKSPACE"])
        / "wt_r23048/studio/frontend/src/features/data-recipes/learning-recipes/product-photos.json"
    )
    payload = json.loads(fixture.read_text(encoding = "utf-8"))
    payload["recipe"]["model_configs"][0]["inference_parameters"]["extra_body"] = {
        "size": "128x128",
        "steps": 150,
        "guidance": 25,
    }
    rid, now = str(uuid.uuid4()), int(time.time() * 1000)
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        ctx = await browser.new_context(viewport = {"width": 1440, "height": 970})
        await ctx.add_init_script(seed_init_script(session, []))
        response = await ctx.request.put(
            f"{session.base_url}/api/data-recipe/recipes/{rid}",
            headers = {"Authorization": f"Bearer {session.access_token}"},
            data = {
                "id": rid,
                "name": "Product photos",
                "payload": payload,
                "createdAt": now,
                "updatedAt": now,
            },
        )
        assert response.ok, response.status
        page = await ctx.new_page()
        try:
            await page.goto(f"{session.base_url}/data-recipes/{rid}", wait_until = "domcontentloaded")
            await page.get_by_role("button", name = "Run", exact = True).first.click(timeout = 60000)
            dialog = page.get_by_role("dialog").last
            await dialog.get_by_role("button", name = "Check recipe", exact = True).click()
            await (
                dialog.get_by_text("Fix these issues first", exact = True)
                .or_(dialog.get_by_text("Ready to run", exact = True))
                .first.wait_for(timeout = 120000)
            )
            await page.wait_for_timeout(600)
            body = await dialog.inner_text()
            errors = [s for s in body.splitlines() if "Model image_model: image" in s]
            shot = out_dir / f"{label.lower()}_check.png"
            await dialog.screenshot(path = str(shot), animations = "disabled")
            return [shot], {"image_errors": errors, "ready": "Ready to run" in body}
        except Exception:
            await page.screenshot(path = str(out_dir / f"{label}_debug.png"))
            raise
        finally:
            await browser.close()
