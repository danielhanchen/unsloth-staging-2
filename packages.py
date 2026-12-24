import importlib.metadata as m, re
want = re.compile(r"^(scipy|scikit-learn|numba|llvmlite|librosa|soxr|jsonpath|triton|torch|sentence)", re.I)
print("PACKAGES", sorted(f"{d.metadata['Name']}=={d.version}" for d in m.distributions() if want.match(d.metadata["Name"] or "")), "of", len(list(m.distributions())))
