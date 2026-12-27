from pathlib import Path
import asyncio
from urllib.parse import urlsplit
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat

SITE = "https://news.example.org/"
LINK = "/doc/9214916"


def fixture():
    packages = Path(__file__).resolve().parents[1] / "temp/vue27203/node_modules"
    scripts = "".join(
        "<script>"
        + (packages / name).read_text(encoding = "utf-8").replace("</script>", r"<\/script>")
        + "</script>"
        for name in ("vue/dist/vue.global.prod.js", "vue-router/dist/vue-router.global.prod.js")
    )
    return (
        scripts
        + """<title>News | Vue Router test</title>
    <style>body{margin:32px;font:16px system-ui;color:#243449}
    small{color:#456375;font:600 13px system-ui;letter-spacing:1px}
    h1{font: bold 32px Georgia;margin:14px 0}a{color:#0658ae}
    div{background:#f0f5fa;padding:18px;border-radius:10px;margin-top:24px}
    code{display:block;margin-top:12px;font:15px monospace;overflow-wrap:anywhere}</style>
    <small>VUE ROUTER 4.6.3 &nbsp; / &nbsp; TEST PAGE</small>
    <h1>Latest news</h1><a id="article" href="/doc/9214916">Read article</a>
    <div>Link destination<code id="destination"></code></div>
    <script>
      const router = VueRouter.createWebHistory("/");
      router.push("/news/"); router.replace("/");
      document.querySelector("#destination").textContent = document.querySelector("#article").href;
    </script>"""
    )


async def drive(session, out_dir, label, **_):
    init = seed_init_script(session, [])
    async with open_chat(
        session.base_url,
        init_scripts = [init],
        viewport = (1480, 880),
        video_dir = out_dir / "video",
        video_name = "navigation",
    ) as sp:
        p = sp.page
        p.set_default_timeout(15000)
        requests = []

        async def fetch(route):
            url = route.request.post_data_json["url"]
            requests.append(url)
            html = fixture() if url == SITE else "<title>Article</title><p>Test destination</p>"
            await route.fulfill(
                json = dict(url = url, base = url, html = html, refresh = None),
                headers = {"X-Unsloth-Browser-Kind": "html", "Content-Type": "application/json"},
            )

        await p.route("**/api/browser/fetch", fetch)
        try:
            await p.get_by_role("button", name = "Open side panel", exact = True).hover()
            await p.get_by_role("menuitem", name = "Browser", exact = True).click()
            panel = p.locator('[data-slot="browser-panel"]')
            address = panel.get_by_placeholder("Search or enter a URL").first
            await address.fill(SITE)
            await address.press("Enter")
            frame = panel.frame_locator('iframe[src*="/api/browser/frame"]').frame_locator("iframe")
            dest = frame.locator("#destination")
            await dest.wait_for()
            target = await dest.inner_text()
            assert urlsplit(target).path == LINK, target
            expected = session.base_url if label == "BEFORE" else SITE.rstrip("/")
            assert target == expected + LINK, target
            await p.mouse.move(1, 1)
            await p.wait_for_timeout(450)
            box = await panel.bounding_box()
            box["height"] = min(420, box["height"])
            image = out_dir / "article.png"
            await p.screenshot(path = image, clip = box, animations = "disabled")
            async with p.expect_request("**/api/browser/fetch") as click:
                await frame.locator("#article").click()
            clicked = (await click.value).post_data_json["url"]
            assert clicked == target, clicked
            return [image], dict(href = target, click = clicked)
        except Exception:
            print("panel requests", requests)
            await p.screenshot(path = out_dir / "debug.png")
            raise
