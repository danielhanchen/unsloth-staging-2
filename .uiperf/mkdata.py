"""mkdata.py DIR: small datasets of every kind, with odd values."""
import datetime as dt, decimal, io, json, math, sys, wave, struct
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
from PIL import Image as PI
from datasets import Audio, Dataset, DatasetDict, Features, Image, Sequence, Value
D = Path(sys.argv[1]).resolve(); D.mkdir(parents=True, exist_ok=True)
T = [{"instruction": f"Question {i}?", "input": "" if i % 2 else f"context {i}", "output": f"Answer {i}"} for i in range(40)]
C = [{"messages": [{"role": "user", "content": f"hi {i} \u00e9\u4e2d"}, {"role": "assistant", "content": f"hello {i}"}]} for i in range(40)]
jl = lambda p, rows: p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
jl(D / "alpaca.jsonl", T); jl(D / "chat.jsonl", C); (D / "array.json").write_text(json.dumps(T, indent=1)); (D / "chat_array.json").write_text(json.dumps(C))
import csv
def wcsv(p, rows, d=","):
    with open(p, "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, rows[0], delimiter=d); w.writeheader(); w.writerows(rows)
wcsv(D / "alpaca.csv", T)
odd = [{"id": 10**15 + i, "zip": f"0{i:04}", "score": "" if i == 3 else ("nan" if i == 4 else i / 3), "when": f"2024-01-{i+1:02}", "text": 'quote "x", \u00fc\nline' if i == 2 else f"t{i}", "ok": i % 2 == 0, "none": ""} for i in range(20)]
wcsv(D / "odd.csv", odd); wcsv(D / "tab.tsv", T, "\t")
(D / "bad.csv").write_text('a,b\n1,2\n3,4,5,6\n"unclosed\n'); (D / "empty.csv").write_text(""); (D / "head.csv").write_text("a,b\n"); (D / "latin.csv").write_bytes("text,label\ncaf\xe9,1\n".encode("latin-1"))
(D / "bad.json").write_text('[{"a": 1}, {"a": '); (D / "empty.json").write_text("[]"); (D / "bad.jsonl").write_text('{"a": 1}\n{"a": \n'); (D / "empty.jsonl").write_text(""); (D / "dict.json").write_text(json.dumps({"data": T})); (D / "columns.json").write_text(json.dumps({"q": ["a", "b"], "a": ["c", "d"]}))
jl(D / "odd.jsonl", [{"id": 2**62 + i, "big": i * 1.5e300, "when": "2024-01-02T03:04:05", "nested": {"a": [1, 2, {"b": None}]}, "mixed": i, "nul": None, "text": "x"} for i in range(20)])
(D / "odd.json").write_text(json.dumps([{"id": 2**62 + i, "when": "2024-01-02", "nested": {"a": [1, 2], "b": None}, "text": "\ud83d\ude00 x"} for i in range(20)]))
(D / "mixed.json").write_text(json.dumps([{"messages": [{"role": "user", "content": "text" if i % 2 else [{"type": "text", "text": "part"}]}, {"role": "assistant", "content": "a"}]} for i in range(20)]))
(D / "huge_int.json").write_text(json.dumps([{"a": 2**70 + i, "text": "x"} for i in range(12)])); (D / "nan.json").write_text('[{"a": NaN, "text": "x"}, {"a": 1.5, "text": "y"}]')
(D / "plain.txt").write_text("one\ntwo\n")
tz = dt.timezone.utc
tab = pa.table({"id": pa.array([2**63 - 1, 0, -5], pa.int64()), "u": pa.array([2**64 - 1, 1, 2], pa.uint64()), "f": pa.array([math.nan, math.inf, 1.5]), "f16": pa.array(np.array([1, 2, 3], np.float16)), "d": pa.array([dt.date(2024, 1, 2)] * 3), "ts": pa.array([dt.datetime(2024, 1, 2, 3, 4, 5, 678901)] * 3, pa.timestamp("us")), "tz": pa.array([dt.datetime(2024, 1, 2, tzinfo=tz)] * 3, pa.timestamp("us", "UTC")), "tm": pa.array([dt.time(1, 2, 3)] * 3, pa.time64("us")), "dur": pa.array([dt.timedelta(seconds=5)] * 3), "dec": pa.array([decimal.Decimal("1.230")] * 3), "bin": pa.array([b"\x00\xff", b"", None]), "l": pa.array([[1, 2], [], None]), "st": pa.array([{"a": 1, "b": [b"x"]}] * 3), "t": pa.array(["\u00e9", "", None]), "b": pa.array([True, False, None])})
pq.write_table(tab, D / "odd.parquet")
def png(c, s=(40, 30), fmt="PNG", mode="RGB"): b = io.BytesIO(); PI.new(mode, s, c).save(b, fmt); return b.getvalue()
def wav(n=1600, r=16000):
    b = io.BytesIO(); w = wave.open(b, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(r); w.writeframes(struct.pack(f"<{n}h", *(int(8000 * math.sin(i / 9)) for i in range(n)))); w.close(); return b.getvalue()
Dataset.from_dict({"image": [png((i * 9, 50, 90)) for i in range(12)], "text": [f"cap {i}" for i in range(12)]}, features=Features({"image": Image(), "text": Value("string")})).to_parquet(D / "pictures.parquet")
Dataset.from_dict({"images": [[png((i * 9, 50, 90)), png((1, i, 2, 100), mode="RGBA")] for i in range(12)], "messages": [C[i]["messages"] for i in range(12)]}, features=Features({"images": [Image()], "messages": [{"role": Value("string"), "content": Value("string")}]})).to_parquet(D / "many_pictures.parquet")
au = pa.table({"audio": pa.array([{"bytes": wav(1600 + 100 * i), "path": f"a{i}.wav"} for i in range(12)]), "text": [f"said {i}" for i in range(12)]})
Dataset(au, None).cast(Features({"audio": Audio(sampling_rate=16000), "text": Value("string")})).to_parquet(D / "sound.parquet")
Dataset(pa.table({"audio": pa.array([{"bytes": b"not a sound", "path": "a.wav"}] * 12), "text": ["x"] * 12}), None).cast(Features({"audio": Audio(sampling_rate=16000), "text": Value("string")})).to_parquet(D / "bad_sound.parquet")
Dataset.from_list(T).to_parquet(D / "alpaca.parquet"); (D / "bad.parquet").write_bytes(b"PAR1 no PAR1")
for n, e in (("two_parquet", "parquet"), ("two_csv", "csv"), ("two_jsonl", "jsonl"), ("two_json", "json")):
    d = D / n; d.mkdir(exist_ok=True)
    for k in range(2):
        r = T[k * 20:k * 20 + 20]; p = d / f"part{k}.{e}"
        Dataset.from_list(r).to_parquet(p) if e == "parquet" else wcsv(p, r) if e == "csv" else jl(p, r) if e == "jsonl" else p.write_text(json.dumps(r))
(D / "nothing").mkdir(exist_ok=True); Dataset.from_list(T).save_to_disk(D / "saved"); DatasetDict({"train": Dataset.from_list(T), "test": Dataset.from_list(C)}).save_to_disk(D / "saved_dict"); Dataset.from_parquet(str(D / "pictures.parquet"), cache_dir=str(D.parent / "c")).save_to_disk(D / "saved_pictures")
