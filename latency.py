import httpx, time, statistics
c = httpx.Client(follow_redirects=False); t = []
for i in range(12):
    a = time.time(); r = c.get("https://huggingface.co/api/models/unsloth/Z-Image-Turbo-GGUF"); t.append(time.time() - a)
print(round(statistics.median(t[1:]), 3))
