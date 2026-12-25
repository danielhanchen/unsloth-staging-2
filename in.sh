set -u
. /etc/os-release; echo "== $PRETTY_NAME $(uname -m)"
(command -v apt-get >/dev/null && apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 python3-pip python3-venv ca-certificates libstdc++6 || dnf install -y -q python3.12 python3.12-pip || dnf install -y -q python3 python3-pip) >/i.log 2>&1
mkdir -p /t; P=$(command -v python3.14 || command -v python3.12 || command -v python3); command -v gcc clang cc; echo "compiler rc=$?"; ldd --version | head -1
mkdir -p /t/lib && cp /w/stubs/* /t/lib && echo /t/lib > /etc/ld.so.conf.d/t.conf && ldconfig
fail=0
for v in 3.6.0 3.7.1 3.8.0 3.9.0; do
  rm -rf /s; $P -m pip install -q --no-deps --root-user-action=ignore --target /s triton==$v >/t/p 2>&1 || { echo "SKIP triton $v: $(tail -1 /t/p | cut -c1-120)"; continue; }
  $P -m pip install -q --no-deps --root-user-action=ignore --target /s numpy /w/dist/*$(uname -m).whl >/t/p 2>&1 || { tail -3 /t/p; fail=1; }
  for h in without with; do for b in nvidia amd; do HOME=/h$v$h PYTHONPATH=/s TRITON_LIBHIP_PATH=/t/lib/libamdhip64.so $P /w/load.py $v $h $b || fail=1; done; done
done
exit $fail
