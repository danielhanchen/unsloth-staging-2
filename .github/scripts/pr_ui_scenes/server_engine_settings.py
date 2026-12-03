from pathlib import Path

from pr_ui_scenes._common import Session, api_get
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


async def drive(session: Session, out_dir: Path, label: str, **_: object):
    rows = api_get(session, "/api/engines")
    engines = {row["engine"] for row in rows}
    expected = {"vllm", "sglang"}
    if label.lower() == "after":
        expected.update({"tabbyapi", "strata"})
    if engines != expected:
        raise AssertionError(f"{label}: expected {sorted(expected)}, got {sorted(engines)}")

    init = seed_init_script(session, [])
    async with open_chat(session.base_url, init_scripts = [init], headless = True) as browser:
        page = browser.page
        await page.goto(f"{session.base_url}/chat", wait_until = "domcontentloaded")
        await page.get_by_role("button", name = "Settings", exact = True).click()
        dialog = page.get_by_role("dialog")
        await dialog.get_by_role("button", name = "About", exact = True).click()
        section = dialog.locator('section[data-settings-label="More engines"]')
        for name in ("vLLM", "SGLang", "ExLlamaV3", "Strata"):
            element = section.get_by_text(name, exact = True)
            if name in ("vLLM", "SGLang") or label.lower() == "after":
                await element.wait_for(state = "visible")
            elif await element.count():
                raise AssertionError(f"{name} unexpectedly visible on {label}")
        shot = out_dir / f"{label.lower()}_inference_engines.png"
        await section.screenshot(path = str(shot))
    return [shot], {"engines": sorted(engines)}
