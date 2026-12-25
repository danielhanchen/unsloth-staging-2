set -u
(apt-get update -qq && apt-get install -y -qq --no-install-recommends python3-venv ca-certificates curl) >/i.log 2>&1
command -v gcc clang cc; echo "compiler rc=$?"
mkdir -p /t/lib && cp /w/stubs/* /t/lib && echo /t/lib > /etc/ld.so.conf.d/t.conf && ldconfig
python3 -m venv /u && /u/bin/pip install -q uv && /u/bin/uv venv -q --managed-python --python 3.13 /v && /u/bin/uv pip install -q --python /v/bin/python triton==3.9.0 numpy ziglang==0.17.1
cat > /z.py <<'P'
import sys, time, logging, importlib.util
from triton.backends.nvidia.driver import CudaUtils
if sys.argv[1] == "studio":
    s = importlib.util.spec_from_file_location("cc", "/w/linux_cc.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    print("compiler:", m.ensure_linux_c_compiler(logging.getLogger("x")))
t = time.time()
try: CudaUtils(); print(sys.argv[1], "loaded in %.2f s" % (time.time() - t))
except Exception as e: print(sys.argv[1], "FAILED:", str(e)[:200])
P
export HOME=/h; mkdir -p /h
/v/bin/python /z.py plain; /v/bin/python /z.py studio; rm -rf /h/.triton; /v/bin/python /z.py studio; /v/bin/python /z.py studio; du -shL /v/lib/python3.13/site-packages/ziglang
