import json
from pathlib import Path
from playwright.async_api import async_playwright
from pr_ui_scenes._common import api_get


async def drive(session, out_dir: Path, label: str, **kwargs):
    repo = "studio-test/Qwen4-35B-A3B-GGUF"
    rows = api_get(session, "/v1/models")["data"]
    hits = [r for r in rows if r["id"].casefold() == repo.casefold()]
    assert len(hits) == 1, [r["id"] for r in rows if "studio-test" in r["id"]]
    row = hits[0]
    vision = row["capabilities"]["vision"]
    assert row["loaded"] is False
    assert vision is (label.upper() == "AFTER"), (label, vision)
    shot = out_dir / f"{label}_vision.png"
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless = True)
        try:
            page = await browser.new_page(
                viewport = {"width": 640, "height": 560}, device_scale_factor = 1.5
            )
            await page.set_extra_http_headers({"Authorization": f"Bearer {session.access_token}"})
            resp = await page.goto(session.base_url + "/v1/models/" + row["id"])
            assert resp.status == 200
            parsed = await resp.json()
            assert parsed["capabilities"]["vision"] is vision and not parsed["loaded"]
            pre = page.locator("pre")
            await pre.wait_for()
            await pre.evaluate(r"""el => {
                const lines = JSON.stringify(JSON.parse(el.textContent), null, 2).split('\n');
                el.replaceChildren(...lines.map(line => {
                    const span = document.createElement('span');
                    span.textContent = line + '\n';
                    if (line.trim().startsWith('"vision":')) span.className = 'vision';
                    return span;
                }));
            }""")
            assert json.loads(await pre.inner_text()) == parsed
            await page.add_style_tag(
                content = "pre {font: 17px/1.4 monospace; overflow-wrap:anywhere; white-space:pre-wrap; margin:0; padding:14px;} .vision {background:#ffe498; font-weight:bold}"
            )
            await pre.screenshot(path = str(shot))
        finally:
            await browser.close()
    return [shot], {"id": row["id"], "loaded": False, "vision": vision}
