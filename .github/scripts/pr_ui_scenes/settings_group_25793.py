from pathlib import Path

from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


async def drive(session, out_dir: Path, label: str, **kwargs):
    after = label == "AFTER"
    shots, facts = [], {}
    async with open_chat(
        session.base_url,
        init_scripts = [seed_init_script(session, [])],
        viewport = (1440, 980),
        video_dir = out_dir / "video",
        video_name = "settings",
    ) as studio:
        page = studio.page
        await page.get_by_role("button", name = "Settings", exact = True).click(timeout = 30000)
        dialog = page.get_by_role("dialog").last
        await dialog.wait_for()
        try:
            for tab, feature, before, name in (
                ("general", "Signed-in devices", "Change password", "devices"),
                ("general", "Test connection", "Download speed limit", "proxy"),
                ("chat", "Blocked sites", "Images from web search", "search"),
                (
                    "data",
                    "Confirm before deleting messages",
                    "Ask before deleting individual chats.",
                    "delete",
                ),
            ):
                await dialog.get_by_test_id("settings-tab-" + tab).click()
                new = dialog.get_by_text(feature, exact = True).first
                anchor = new if after else dialog.get_by_text(before, exact = True).first
                await anchor.wait_for(timeout = 20000)
                await anchor.evaluate("e => e.scrollIntoView({block:'center',behavior:'instant'})")
                if after and name == "devices":
                    await anchor.click()
                    await dialog.get_by_text("This device", exact = True).first.wait_for(
                        timeout = 10000
                    )
                await page.wait_for_timeout(320)
                facts[name] = await new.is_visible()
                assert facts[name] == after, (name, facts)
                path = out_dir / f"{label.lower()}_{name}.png"
                await dialog.screenshot(path = str(path), animations = "disabled")
                shots.append(path)
        except Exception:
            await page.screenshot(path = str(out_dir / "failure.png"))
            (out_dir / "dialog.txt").write_text(await dialog.inner_text(), encoding = "utf-8")
            raise
    return shots, facts
