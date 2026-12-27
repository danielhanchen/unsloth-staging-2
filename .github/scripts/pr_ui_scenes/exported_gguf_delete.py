"""A one-quant Studio export, without loading weights."""

import struct
from pr_ui_scenes._common import api_get, open_menu
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


async def drive(session, out_dir, label, **kwargs):
    name = "Finch-Chat"
    folder = session.home / "exports" / name
    folder.mkdir(parents = True, exist_ok = True)
    weight = folder / "Finch-Chat.Q4_K_M.gguf"
    weight.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 0))

    def listed():
        return any(
            row["adapter_path"] == str(weight)
            for row in api_get(session, "/api/models/loras")["loras"]
        )

    assert listed(), "fixture not discovered by Studio"
    out_dir.mkdir(parents = True, exist_ok = True)
    shot = out_dir / f"{label.lower()}_menu.png"
    async with open_chat(
        session.base_url,
        init_scripts = [seed_init_script(session, [])],
        viewport = (1440, 960),
        video_dir = out_dir,
        video_name = label.lower(),
    ) as sp:
        p = sp.page
        try:
            await p.get_by_text("Select model", exact = True).first.click()
            await p.get_by_placeholder("Search on device models").wait_for(timeout = 20000)
            row = p.locator("[data-model-picker-option]").filter(has_text = name).first
            await row.wait_for(timeout = 20000)
            await row.get_by_text("Q4_K_M", exact = True).wait_for(timeout = 15000)
            await row.hover()
            menu = p.locator(".composer-row-menu:visible").first
            await open_menu(p, row.locator(".composer-row-dots").first, menu)
            await p.wait_for_timeout(350)
            text = await menu.inner_text()
            print(label, "row", await row.inner_text(), "menu", text, flush = True)
            assert "Favorite" in text
            box = await row.bounding_box()
            popup = await menu.bounding_box()
            clip = {
                "x": max(0, min(1440 - 474, min(box["x"], popup["x"]) - 20)),
                "y": max(0, min(960 - 375, min(box["y"], popup["y"]) - 115)),
                "width": 474,
                "height": 375,
            }
            await p.screenshot(path = shot, clip = clip)
            delete = menu.get_by_text("Delete", exact = True)
            has_delete = await delete.is_visible()
            assert has_delete == (label == "AFTER"), text
            if has_delete:
                await delete.click()
                dialog = (
                    p.get_by_role("alertdialog")
                    .or_(p.get_by_role("dialog"))
                    .filter(has_text = "Delete exported GGUF variant?")
                    .last
                )
                await dialog.wait_for(timeout = 8000)
                message = await dialog.inner_text()
                assert name in message and "Q4_K_M" in message, message
                await dialog.screenshot(path = out_dir / "confirm.png")
                async with p.expect_response(
                    lambda r: r.url.endswith("/api/models/delete-finetuned")
                    and r.request.method == "DELETE"
                ) as deletion:
                    await dialog.get_by_role("button", name = "Delete", exact = True).click()
                assert (await deletion.value).status == 200
                assert not weight.exists() and not listed()
                await row.wait_for(state = "hidden", timeout = 10000)
            return [shot], {"delete": has_delete, "file_on_disk": weight.exists()}
        except Exception:
            await p.screenshot(path = out_dir / f"{label}_debug.png")
            raise
