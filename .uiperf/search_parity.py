"""Same search dialog? Walks two builds through the same keys and clicks on the same chats, files and projects (real server) and compares the dialog's HTML (what is on screen) and every pixel after each step.
search_parity.py --src CHECKOUT --a DIST --b DIST --out DIR [--chats 400 --files 300]"""
import sys; from pathlib import Path
SRC = (Path(__file__).parent / "library_parity.py").read_text()
SRC = SRC.replace('"--chats", "20", "--projects", "3"', '"--chats", "400", "--projects", "30"')
# What a user can see or reach: rows far below the list are empty boxes in the new build, so only rows inside the list count.
SRC = SRC[:SRC.index('HTML = r"""')] + '''HTML = r"""() => { const d = document.querySelector('.chat-search-surface'); if (!d) return 'closed ' + document.activeElement?.tagName; const l = d.querySelector('[cmdk-list]'), b = l.getBoundingClientRect(); const c = d.cloneNode(true);
  const own = [...l.querySelectorAll('[cmdk-item]')].filter((e) => { const r = e.getBoundingClientRect(); return r.bottom > b.top && r.top < b.bottom; }).map((e) => e.outerHTML).join('\\\\n'); c.querySelector('[cmdk-list]').innerHTML = own; const pop = [...document.querySelectorAll('[role=menu]')].map((e) => e.outerHTML).join('\\\\n');
  return (c.outerHTML + pop + ' height ' + l.scrollHeight + ' at ' + l.scrollTop).replace(/(radix-)?[«_:]r[_:]?[0-9a-z]+[»_:]/g, 'ID').replace(/ style=""/g, ''); }"""
''' + SRC[SRC.index('BUSY = '):]
i, j = SRC.index('        page.goto(base + "/library?show=all"'), SRC.index('        def settle():'); SRC = SRC[:i] + '        page.goto(base + "/chat", wait_until="load")\n' + SRC[j:]
i, j = SRC.index('        scroll = lambda y'), SRC.index('        got["errors"] = errors')
SRC = SRC[:i] + '''        page.wait_for_function("() => /Chat [0-9]+ about/.test(document.body.innerText)", timeout=60000)
        try: page.get_by_role("button", name="Later").first.click(timeout=4000)
        except Exception: pass
        page.wait_for_timeout(3000); key = lambda k, n=1: [page.keyboard.press(k, delay=20) for _ in range(n)]; box = page.locator(".chat-search-surface input").first
        tab = lambda name: page.locator(".chat-search-surface [role=tab]", has_text=re.compile(f"^{name}$")).click()
        listed = lambda y: page.evaluate("(y) => { const l = document.querySelector('.chat-search-surface [cmdk-list]'); l.scrollTop = y < 0 ? l.scrollHeight : y; }", y)
        page.mouse.move(720, 40); step("search opened", lambda: key("Meta+k" if a.engine == "webkit" else "ControlOrMeta+k")); step("typed", lambda: page.keyboard.type("harbour", delay=40)); step("no match", lambda: page.keyboard.type("zzz", delay=40)); step("cleared", lambda: box.fill(""))
        step("chats", lambda: tab("Chats")); step("5 down", lambda: key("ArrowDown", 5)); step("40 more down", lambda: key("ArrowDown", 40)); step("30 up", lambda: key("ArrowUp", 30)); step("end", lambda: key("End")); step("3 up from the end", lambda: key("ArrowUp", 3)); step("home", lambda: key("Home")); step("typed in chats", lambda: page.keyboard.type("river", delay=40)); step("end of the matches", lambda: key("End")); step("cleared in chats", lambda: box.fill(""))
        step("scrolled to the middle", lambda: listed(6000)); step("scrolled to the end", lambda: listed(-1)); step("scrolled back", lambda: listed(0))
        step("a row pointed at", lambda: (page.mouse.move(600, 500), page.mouse.move(604, 503))); step("its menu", lambda: page.locator(".chat-search-surface [cmdk-item][data-selected=true] button").first.click()); step("menu closed", lambda: key("Escape")); step("right click on another", lambda: page.mouse.click(560, 420, button="right")); step("closed again", lambda: key("Escape"))
        page.mouse.move(720, 40); step("files", lambda: tab("Files")); step("files, end", lambda: key("End")); step("projects by arrow key", lambda: (box.focus(), key("ArrowLeft"))); step("models", lambda: tab("Models")); step("all", lambda: tab("All"))
        step("a chat opened with Enter", lambda: (tab("Chats"), page.keyboard.type("Chat 37 ", delay=40), page.wait_for_timeout(600), key("Enter"), page.wait_for_timeout(1500))); assert "chat-37" in page.url, page.url
        step("opened again", lambda: key("Meta+k" if a.engine == "webkit" else "ControlOrMeta+k")); step("the end right after a tab switch", lambda: (tab("Chats"), key("End"))); step("closed", lambda: key("Escape"))
''' + SRC[j:]
SRC = SRC.replace("library_parity.json", "search_parity.json").replace('("all, grid", "a range selected", "list: a range")', '("chats", "end", "typed in chats")')
exec(compile(SRC, "search_parity", "exec"))
