import asyncio
from pathlib import Path
from urllib.error import HTTPError

from playwright.async_api import expect

from pr_ui_scenes._common import api_get
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


async def drive(session, out_dir: Path, label: str, **kwargs):
    after = label == "AFTER"
    facts = {}
    try:
        listing = await asyncio.to_thread(api_get, session, "/api/backup")
        facts["backup_route"] = 200
        assert "backups" in listing
    except HTTPError as error:
        facts["backup_route"] = error.code
    assert facts["backup_route"] == (200 if after else 404), facts
    async with open_chat(
        session.base_url,
        init_scripts = [seed_init_script(session, [])],
        viewport = (1440, 980),
        video_dir = out_dir / "video",
        video_name = "backup",
    ) as studio:
        page = studio.page
        await page.get_by_role("button", name = "Settings", exact = True).click(timeout = 30000)
        dialog = page.get_by_role("dialog").last
        await dialog.get_by_test_id("settings-tab-data").click()
        panel = dialog.locator('section[data-settings-label="Backup & restore"]')
        shot = out_dir / f"{label.lower()}_backup.png"
        try:
            anchor = panel if after else dialog.get_by_text("Uploaded files", exact = True).first
            await anchor.wait_for(timeout = 20000)
            await dialog.get_by_text(
                "Open Unsloth Desktop to add a source folder.", exact = False
            ).first.wait_for(timeout = 20000)
            await anchor.evaluate("e => e.scrollIntoView({block:'center',behavior:'instant'})")
            facts["panel"] = await panel.is_visible()
            assert facts["panel"] == after
            mask = []
            if after:
                settings = await asyncio.to_thread(api_get, session, "/api/backup/settings")
                mask = [panel.get_by_text(settings["folder"], exact = True)]
                await mask[0].wait_for()
                await panel.get_by_role("button", name = "Back up", exact = True).click()
                row = panel.get_by_role("button", name = "Restore:").first
                await expect(row).to_be_enabled(timeout = 30000)
                await expect(panel.get_by_role("button", name = "Restore:")).to_have_count(
                    len(listing["backups"]) + 1, timeout = 30000
                )
                await panel.evaluate("e => e.scrollIntoView({block:'center',behavior:'instant'})")
            await page.wait_for_timeout(350)
            await dialog.screenshot(
                path = str(shot), animations = "disabled", mask = mask, mask_color = "#d8dbdd"
            )
            if after:
                await row.click()
                confirm = page.get_by_role("alertdialog")
                await confirm.get_by_text("Restore this backup?", exact = True).wait_for()
                await confirm.get_by_role("button", name = "Restore", exact = True).click()
                cancel = panel.get_by_role("button", name = "Cancel restore", exact = True)
                await cancel.wait_for(timeout = 30000)
                staged = await asyncio.to_thread(api_get, session, "/api/backup")
                assert staged["pending_restore"] in {b["name"] for b in staged["backups"]}
                await cancel.click()
                await cancel.wait_for(state = "hidden")
                assert not (await asyncio.to_thread(api_get, session, "/api/backup"))[
                    "pending_restore"
                ]
                facts["staged_and_cancelled"] = True
                facts["archive_count"] = len(staged["backups"])
        except Exception:
            await page.screenshot(path = str(out_dir / "failure.png"))
            (out_dir / "dialog.txt").write_text(await dialog.inner_text(), encoding = "utf-8")
            raise
    return [shot], facts
