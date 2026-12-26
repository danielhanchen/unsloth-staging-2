"""ab_table.py DIR : every area of a long_thread_ab.py artifact tree, base vs head (main_ms), overlap marked."""
import re, sys
from pathlib import Path
for d in sorted(Path(sys.argv[1]).iterdir()):
    print("##", d.name, (d/"rc.txt").read_text().replace("\n", "; ") if (d/"rc.txt").exists() else "no rc")
    for f in sorted(d.glob("*.txt")):
        if f.stem in ("rc", "shas"): continue
        for l in f.read_text(errors="replace").splitlines():
            c = [x.strip() for x in l.strip().strip("|").split("|")]
            if len(c) < 6 or c[0] in ("area", "---") or c[0].startswith("-"): continue
            nums = lambda s: [float(x) for x in re.findall(r"'(-?[\d.]+)'", s)]
            a, b = nums(c[2]), nums(c[3])
            if not a or not b or max(a+b) < 5: continue
            sep = "SLOWER" if min(b) > max(a) else "faster" if max(b) < min(a) else ""
            if c[1] == "main_ms" or sep: print(f"  {f.stem:8} {c[0]:18} {c[1]:12} {c[2].split(' ')[0]:>7} -> {c[3].split(' ')[0]:>7}  x{c[4]:5} {sep}  {min(a):.0f}-{max(a):.0f} / {min(b):.0f}-{max(b):.0f}")
