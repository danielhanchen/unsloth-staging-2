"""What a start loads per build: files, bytes and gzip of the start page, the chat page on top, and every other page. chunk_stats.py DIST..."""
import gzip, re, sys, os, json
for d in sys.argv[1:]:
    h = open(d + "/index.html").read(); js = lambda ps: [p for p in ps if p.endswith(".js")]
    size = lambda ps: (len(ps), sum(os.path.getsize(d + p) for p in ps), sum(len(gzip.compress(open(d + p, "rb").read(), 6)) for p in ps))
    start = [p for p in re.findall(r'(?:src|href)="(/assets/[^"]+)"', h)]; pre = next(p for p in start if "chat-preload" in p); chat = json.loads(re.search(r"var files = (\[.*?\]);", open(d + pre).read(), re.S)[1])
    allf = ["/assets/" + f for f in os.listdir(d + "/assets")]
    print(f"{os.path.basename(d):12} start {size(start)}  css {len([p for p in start if p.endswith('.css')])}  chat {size(chat)}  together {size(start + chat)}  all js {size(js(allf))}  css files {len([p for p in allf if p.endswith('.css')])}")
