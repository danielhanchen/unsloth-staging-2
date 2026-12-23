import subprocess, os, re, json, sys, time
from concurrent.futures import ThreadPoolExecutor

W = "/tmp/r"
os.makedirs(W, exist_ok = True)
D = os.getcwd()
t0 = time.time()


def sh(c, cwd = W):
    print("$", c[:160], flush = True)
    subprocess.run(c, shell = True, check = True, cwd = cwd)


MB = "c846a220ab355a20ca194c804a7789e6fb6f03c8"
ZS = "0ba23b40d84838035426fa455ac19e3f69c83362"
sh("uv venv -q --python 3.12 v")
PY = W + "/v/bin/python"
sh(
    f"uv pip install -q --python {PY} torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu"
)
sh(f"uv pip install -q --python {PY} -r {D}/req.txt")
sh(
    f"git clone -q --filter=blob:none https://github.com/unslothai/unsloth-zoo zoo && cd zoo && git checkout -q {ZS} && uv pip install -q --python {PY} --no-deps ."
)
sh("git clone -q --filter=blob:none --no-checkout https://github.com/unslothai/unsloth head")
sh(f"git checkout -q {MB}", W + "/head")
sh(f"git worktree add -q ../base {MB}", W + "/head")
sh(f"git apply {D}/head.patch", W + "/head")
sh(f"git apply {D}/base.patch", W + "/base")
pat = re.compile(
    r"cross_entropy|rms|rope|_glu_|qk_norm|layernorm|test_fp8|nvfp4|int4_|int8_|multi_lora|large_head|skinny|inkling2|fused_add|bf16_adamw|flash_adamw|adamw_4bit|torchao_fast|bnb_shim|bnb_triton|pre_volta|flex_attention_needs|test_triton|spoof|triton_off|dora|nf4|float8_training|torch_native|cpu_backend_init|deepseek_v41_indexer|device_helpers"
)
fs = [
    f"tests/{f}"
    for f in sorted(os.listdir(W + "/head/tests"))
    if f.startswith("test_") and f.endswith(".py")
] + [
    f"tests/utils/{f}"
    for f in sorted(os.listdir(W + "/head/tests/utils"))
    if f.startswith("test_flash_adamw")
]
fs = [f for f in fs if pat.search(f) and not re.search("gloo|gguf|sharded", f)]
k, m = int(os.environ["SHARD"]), int(os.environ["SHARDS"])
fs = fs[k::m]
print("files", len(fs), "setup s", round(time.time() - t0), flush = True)
env = {
    **os.environ,
    "UNSLOTH_ALLOW_CPU": "1",
    "PYTHONPATH": "",
    "OMP_NUM_THREADS": "1",
    "CUDA_VISIBLE_DEVICES": "",
}


def run(arm, f):
    try:
        p = subprocess.run(
            [
                PY,
                "-m",
                "pytest",
                "-q",
                "--tb=line",
                "-p",
                "no:cacheprovider",
                "--timeout",
                "300",
                "-rfE",
                f,
            ],
            cwd = f"{W}/{arm}",
            env = env,
            capture_output = True,
            text = True,
            timeout = 1200,
        )
        o, rc = p.stdout, p.returncode
    except subprocess.TimeoutExpired:
        o, rc = "TIMEOUT", "timeout"
    ids = {re.sub(" - .*", "", l) for l in o.splitlines() if l.startswith(("FAILED ", "ERROR "))}
    return rc, ids, o.strip().splitlines()[-1:] or [""], o


def one(f):
    rc, ids, last, o = run("head", f)
    r = dict(file = f, head = rc, last = last[0][-90:])
    if rc not in (0, 5) or ids:
        if not os.path.exists(f"{W}/base/{f}"):
            r["new"] = sorted(ids) or ["file only on head"]
        else:
            brc, bids, bl, _ = run("base", f)
            r.update(base = brc, both = len(ids & bids), blast = bl[0][-90:])
            new = ids - bids
            if new or str(brc) != str(rc):
                rc2, ids2, l2, o2 = run("head", f)
                r["once"] = len(new - ids2)
                new &= ids2
                r["last2"] = l2[0][-90:]
                o = o2 if new else o
            r["new"] = sorted(new)
    print(f"DONE {r['file']} head={r['head']} {r['last']}", flush = True)
    if "base" in r:
        print(
            f"  COMPARE base={r['base']} {r['blast']} | both {r['both']} | once {r.get('once',0)} | NEW {len(r['new'])}",
            flush = True,
        )
    for x in r.get("new", [])[:12]:
        print("  NEW", x[-200:], flush = True)
    if r.get("new") or r.get("once"):
        for l in [l for l in o.splitlines() if re.search("Error|error|assert", l)][:6]:
            print("  ERR", l[-300:], flush = True)
    return r


with ThreadPoolExecutor(4) as ex:
    rs = list(ex.map(one, fs))
n = lambda k: sum(int(m) for r in rs for m in re.findall(rf"(\d+) {k}", r["last"]))
print(
    "SUMMARY files",
    len(rs),
    "passed",
    n("passed"),
    "failed",
    n("failed"),
    "skipped",
    n("skipped"),
    "failing on both",
    sum(r.get("both", 0) for r in rs),
    "NEW ON HEAD",
    sum(len(r.get("new", [])) for r in rs),
    "minutes",
    round((time.time() - t0) / 60, 1),
)

bad = [(r["file"], x) for r in rs for x in r.get("new", []) if x != "file only on head"]
sys.exit(1 if bad or not rs else 0)
