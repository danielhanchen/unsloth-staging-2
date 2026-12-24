"""One arm: replies cut in the text and continued, on the backend at STUDIO_BACKEND, through the real chat route.
usage: STUDIO_BACKEND=<tree>/studio/backend python continue_probe.py OUT REPO[,REPO...] [--asks N]"""

import json, os, sys, tempfile, time

os.environ.setdefault("UNSLOTH_STUDIO_HOME", tempfile.mkdtemp(prefix = "conthome_"))
sys.path.insert(0, os.environ["STUDIO_BACKEND"])

ASK = [
    "Write a Python function that returns the even numbers of a list. Code only.",
    "Write a Python function that transposes a matrix given as a list of rows. Code only.",
    "List five fruits, one per line, with one fact about each.",
    "Explain in one paragraph why the sky is blue.",
    "Write a small HTML page with a heading and a table of three cities.",
    "Write a Python function that counts the words of a text. Code only.",
    "Explain in one paragraph how a bicycle stays upright.",
    "Write a short story about a lighthouse keeper.",
]


def main():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from auth.authentication import get_current_subject
    from core.inference.orchestrator import get_inference_backend
    from routes import inference as R
    from utils.models.model_config import ModelConfig

    print("TREE", R.__file__, flush = True)
    asks = int(sys.argv[sys.argv.index("--asks") + 1]) if "--asks" in sys.argv else len(ASK)
    app = FastAPI()
    app.include_router(R.router, prefix = "/v1")
    app.dependency_overrides[get_current_subject] = lambda: "probe"
    client, be, rows, own = TestClient(app), get_inference_backend(), [], []

    def post(
        messages,
        n,
        stream = True,
        **kw,
    ):
        body = {
            "model": "default",
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": n,
            "stream": stream,
            "enable_thinking": False,
            **kw,
        }
        r = client.post("/v1/chat/completions", json = body)
        if r.status_code != 200:
            print("HTTP", r.status_code, r.text[:300], flush = True)
            return None
        if not stream:
            m = r.json()["choices"][0]["message"]
            return m.get("reasoning_content") or "", m.get("content") or ""
        thought = text = ""
        for line in r.text.splitlines():
            if line.startswith("data: {"):
                d = json.loads(line[6:])
                if "error" in d:
                    print("SSE", str(d)[:300], flush = True)
                for c in d.get("choices") or ():
                    thought += c["delta"].get("reasoning_content") or ""
                    text += c["delta"].get("content") or ""
        return thought, text

    for repo in sys.argv[2].split(","):
        t = time.time()
        ok = False
        if repo.endswith("-mlx"):  # weights under a name the loader does not know
            import glob
            from huggingface_hub import snapshot_download

            name, src = repo, snapshot_download(repo)
            repo = os.path.join(tempfile.mkdtemp(), repo.split("/")[-1])
            os.makedirs(repo)
            for f in glob.glob(src + "/*"):
                b = os.path.basename(f)
                os.symlink(
                    os.path.realpath(f),
                    os.path.join(repo, "model.safetensors" if b.startswith("weights") else b),
                )
        try:
            ok = be.load_model(
                ModelConfig.from_identifier(repo), max_seq_length = 4096, load_in_4bit = False
            )
        except Exception as e:
            print("LOADERR", repo, repr(e)[:400], flush = True)
        info = be.models.get(be.active_model_name) or {} if ok else {}
        mlx = bool(info.get("is_mlx"))
        print(
            "LOADED",
            ok,
            repo.split("/")[-1],
            "mlx",
            mlx,
            "vision",
            bool(info.get("is_vision")),
            round(time.time() - t),
            "s",
            flush = True,
        )
        if not ok:
            continue

        def row(kind, ask, cut, was, now, **kw):
            if now is None:
                return
            rows.append(
                dict(
                    repo = repo.split("/")[-1],
                    kind = kind,
                    ask = ask,
                    before = cut[-24:],
                    was = was[:24],
                    now = now[:40],
                    kept = now[:1].isspace(),
                    glued = cut[-1:].isalnum() and now[:1].isalnum(),
                    **kw,
                )
            )
            print("ROW", json.dumps(rows[-1], ensure_ascii = False), flush = True)

        for k, ask in enumerate(ASK[:asks]):
            user = {"role": "user", "content": ask}
            got = post([user], 160)
            if not got:
                continue
            whole = got[1]
            own.append(dict(repo = repo, ask = k, text = got))
            js = post([user], 160, stream = False)
            own.append(dict(repo = repo, ask = k, json = js))
            own.append(dict(repo = repo, ask = k, stop = post([user], 60, stop = ["ZZZ"])))
            gaps = [
                i
                for i in range(20, len(whole) - 40)
                if whole[i] in " \n"
                and not whole[i - 1].isspace()
                and "```" not in whole[max(0, i - 12) : i]
            ]
            for ch, name in ((" ", "space"), ("\n", "line break")):
                at = [i for i in gaps if whole[i] == ch]
                for j, i in enumerate(
                    [at[len(at) * q // 4] for q in (1, 2, 3)] if len(at) >= 4 else at[:3]
                ):
                    go = [user, {"role": "assistant", "content": whole[:i]}]
                    row(
                        name,
                        k,
                        whole[:i],
                        whole[i:],
                        (post(go, 24, continue_final_message = True) or (0, None))[1],
                    )
                    if j == 0:
                        row(
                            name + ", stop string",
                            k,
                            whole[:i],
                            whole[i:],
                            (post(go, 24, continue_final_message = True, stop = ["ZZZ"]) or (0, None))[
                                1
                            ],
                        )
                        row(
                            name + ", tools",
                            k,
                            whole[:i],
                            whole[i:],
                            (
                                post(
                                    go,
                                    24,
                                    continue_final_message = True,
                                    enable_tools = True,
                                    enabled_tools = ["web_search"],
                                    permission_mode = "off",
                                )
                                or (0, None)
                            )[1],
                        )
                        row(
                            name + ", json",
                            k,
                            whole[:i],
                            whole[i:],
                            (post(go, 24, stream = False, continue_final_message = True) or (0, None))[
                                1
                            ],
                        )
                        e = i
                        while whole[e].isspace():
                            e += 1
                        now = (
                            post(
                                [user, {"role": "assistant", "content": whole[:e]}],
                                24,
                                continue_final_message = True,
                            )
                            or (0, None)
                        )[1]
                        row(f"cut after the {name}", k, whole[:e], whole[e:], now)
            mid = next(
                (
                    i
                    for i in range(len(whole) // 2, len(whole) - 20)
                    if whole[i - 1].isalpha() and whole[i].isalpha()
                ),
                None,
            )
            if mid:
                row(
                    "inside a word",
                    k,
                    whole[:mid],
                    whole[mid:],
                    (
                        post(
                            [user, {"role": "assistant", "content": whole[:mid]}],
                            24,
                            continue_final_message = True,
                        )
                        or (0, None)
                    )[1],
                )
            if mlx:
                thought = (post([user], 160, enable_thinking = True) or ("", ""))[0]
                at = [
                    i
                    for i in range(20, len(thought) - 20)
                    if thought[i] == " " and thought[i - 1].isalnum()
                ]
                for i in [at[len(at) * q // 4] for q in (1, 3)] if len(at) >= 4 else []:
                    got = post(
                        [
                            user,
                            {"role": "assistant", "content": "", "reasoning_content": thought[:i]},
                        ],
                        24,
                        enable_thinking = True,
                        continue_final_message = True,
                    )
                    row("thought", k, thought[:i], thought[i:], got and got[0])
        be.unload_model(be.active_model_name)
    json.dump(dict(rows = rows, own = own), open(sys.argv[1], "w"), ensure_ascii = False)
    print("DONE", len(rows), flush = True)
    os._exit(0)


if __name__ == "__main__":  # the model's process imports this file again
    main()
