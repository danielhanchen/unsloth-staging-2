from playwright.async_api import expect

from pr_ui_scenes._common import api_get
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


async def drive(session, out_dir, label, **kwargs):
    rows = {row["engine"]: row for row in api_get(session, "/api/engines")}
    after = label.lower() == "after"
    assert rows["tabbyapi"]["unsupported_reason"] == (
        None if after else "ExLlamaV3 runs on Linux x86_64."
    ), rows["tabbyapi"]
    assert not any(row["installed"] or row["job"]["state"] == "running" for row in rows.values())
    async with open_chat(session.base_url, init_scripts = [seed_init_script(session, [])]) as browser:
        page = browser.page
        await page.goto(f"{session.base_url}/chat", wait_until = "domcontentloaded")
        await page.get_by_role("button", name = "Settings", exact = True).click()
        dialog = page.get_by_role("dialog")
        await dialog.get_by_role("button", name = "About", exact = True).click()
        section = dialog.locator('section[data-settings-label="More engines"]')
        await expect(section.get_by_text("Strata", exact = True)).to_be_visible(timeout = 30000)
        row = section.get_by_text("ExLlamaV3", exact = True).locator(
            "xpath=ancestor::div[descendant::button][1]"
        )
        install = row.get_by_role("button", name = "Install", exact = False)
        if after:
            await expect(install).to_be_enabled()
        else:
            await expect(install).to_be_disabled()
        shot = out_dir / f"{label.lower()}-windows-exllama.png"
        await section.screenshot(path = str(shot))
    return [shot], {
        "tabby_install_enabled": after,
        "unsupported_reason": rows["tabbyapi"]["unsupported_reason"],
    }
