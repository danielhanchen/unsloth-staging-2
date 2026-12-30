#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# dev_unix.sh : Unsloth as a user gets it, on a Mac (or Linux), in a folder of its own: the version before, used; `unsloth studio update`, used; a fresh install, used with chat, picture, MLX, training; all pages in a browser. HOME and UNSLOTH_HOME are inside WORK, so the owner's Unsloth, profile, apps and settings are not touched; at the end the installs of this test are deleted.
# WHEEL = file of a wheel that is not on PyPI yet: it is served from this machine (127.0.0.1:18977) and LINKS is set by itself.
# NOFRESH=1: the short form, no fresh install, the pages are looked at in the updated one
# env: WORK VERSION TAG, OLDVER OLDGIT OLDTAG; for a version that is not on PyPI yet: LINKS = address of a folder with its wheel, INSTALLER = address of its install.sh (then the update runs that installer over the old one)
set -u; HERE=$(cd "$(dirname "$0")" && pwd); mkdir -p "$WORK/h" "$WORK/t"; cd "$WORK" || exit 3; [ -e "$WORK/uh" ] || [ -e "$WORK/uf" ] && { echo "STOP: $WORK/uh or uf exists"; exit 3; }
OLDVER=${OLDVER:-2026.12.16} OLDGIT=${OLDGIT:-v0.1.942-beta} OLDTAG=${OLDTAG:-b13683-mix-c46bd51} INSTALLER=${INSTALLER:-https://unsloth.ai/install.sh} LINKS=${LINKS:-}
E="env -i PATH=/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin HOME=$WORK/h TMPDIR=$WORK/t LANG=en_US.UTF-8 UNSLOTH_SKIP_AUTOSTART=1 PYTHONUTF8=1"; M=; [ "$(uname)" = Darwin ] && M=--mlx
get() { for k in 1 2 3 4 5 6; do curl -fsSL -o "$2" "$1" && return 0; sleep 10; done; echo "STOP: no $1"; exit 4; }
mins() { echo "$(( ($(date +%s) - $1) / 60 )) min $(( ($(date +%s) - $1) % 60 )) s"; }
ver() { "$1/studio/unsloth_studio/bin/python" -c "import importlib.metadata as m
def v(p):
  try: return m.version(p)
  except Exception: return None
print('VERSIONS', {p: v(p) for p in ('unsloth','unsloth_zoo','torch','mlx','mlx-lm','mlx-vlm','transformers')})"; }
use() { $E ${DEV_ALSO:+DEV_ALSO="$DEV_ALSO"} UNSLOTH_HOME="$1" "$1/studio/unsloth_studio/bin/python" "$HERE/dev_use.py" "$2" "$WORK/$2.json" "${@:3}" ${NOCARD:+--no-card}; }
get "https://raw.githubusercontent.com/unslothai/unsloth/$OLDGIT/install.sh" old.sh; get "$INSTALLER" new.sh; echo "unsloth==$OLDVER" > c.txt; [ "$OLDVER" != 2026.12.17 ] || echo "unsloth_zoo==2026.12.14" >> c.txt
grep -q 'import gzip, json, platform, re' new.sh && echo "INSTALLER repaired" || echo "INSTALLER WITHOUT the repair of #27769"
t=$(date +%s); $E UNSLOTH_HOME="$WORK/uh" UV_CONSTRAINT="$WORK/c.txt" UNSLOTH_LLAMA_RELEASE_TAG="$OLDTAG" sh old.sh > install_old.log 2>&1 < /dev/null; r1=$?; echo "INSTALL old exit $r1 after $(mins "$t")"; ver "$WORK/uh"
use "$WORK/uh" before --tag "$OLDTAG" --version "$OLDVER"; u1=$?
if [ -n "${WHEEL:-}" ]; then WH=$( (shasum -a 256 "$WHEEL" 2>/dev/null || sha256sum "$WHEEL") | cut -c1-12); mkdir -p "$WORK/srv/$WH"; cp "$WHEEL" "$WORK/srv/$WH/"; cp "$(dirname "$WHEEL")"/unsloth_zoo-*.whl "$WORK/srv/$WH/" 2>/dev/null; echo "WHEEL sha256 $WH"; "$WORK/uh/studio/unsloth_studio/bin/python" -c "import sys; print(sys._base_executable)" > basepy; "$(cat basepy)" -m http.server 18977 --bind 127.0.0.1 --directory "$WORK/srv" > http.log 2>&1 & WEB=$!; sleep 3; LINKS=http://127.0.0.1:18977/$WH/; fi
t=$(date +%s); if [ -n "$LINKS" ]; then $E UNSLOTH_HOME="$WORK/uh" UV_FIND_LINKS="$LINKS" ${DEV_LLAMA:+UNSLOTH_LLAMA_RELEASE_TAG="$DEV_LLAMA"} sh new.sh > update.log 2>&1 < /dev/null; else $E UNSLOTH_HOME="$WORK/uh" "$WORK/uh/studio/bin/unsloth" studio update > update.log 2>&1 < /dev/null; fi; r2=$?; echo "UPDATE exit $r2 after $(mins "$t")"; ver "$WORK/uh"
use "$WORK/uh" after --tag "$TAG" --version "$VERSION" ${WHEEL:+--wheel "$WHEEL"} $M; u2=$?; echo "PART UPDATE $([ "$r1$u1$r2$u2" = 0000 ] && echo PASS || echo FAIL) | install $r1 before $u1 update $r2 after $u2"
F=uf; if [ -n "${NOFRESH:-}" ]; then F=uh r3=0 u3=0; echo "PART FRESH left out (short form)"; else
t=$(date +%s); $E UNSLOTH_HOME="$WORK/uf" ${LINKS:+UV_FIND_LINKS="$LINKS"} ${DEV_LLAMA:+UNSLOTH_LLAMA_RELEASE_TAG="$DEV_LLAMA"} sh new.sh > install_new.log 2>&1 < /dev/null; r3=$?; echo "INSTALL fresh exit $r3 after $(mins "$t")"; ver "$WORK/uf"
use "$WORK/uf" fresh --tag "$TAG" --version "$VERSION" ${WHEEL:+--wheel "$WHEEL"} $M $( [ -n "${NOCARD:-}" ] || echo --train ); u3=$?; echo "PART FRESH $([ "$r3$u3" = 00 ] && echo PASS || echo FAIL) | install $r3 use $u3"
fi
P=$("$WORK/$F/studio/unsloth_studio/bin/python" -c "import sys; print(sys._base_executable)"); $E "$P" -m venv pw; $E pw/bin/python -m pip install -q playwright; $E pw/bin/python -m playwright install ${DEPS:-} chromium > pw.log 2>&1
$E UNSLOTH_HOME="$WORK/$F" pw/bin/python "$HERE/cand_browser.py" "$WORK/browser.json"; b=$?; echo "PART PAGES $([ $b = 0 ] && echo PASS || echo FAIL)"
[ ! -f "$HERE/monitor_speed.py" ] || $E UNSLOTH_HOME="$WORK/$F" pw/bin/python "$HERE/monitor_speed.py" "$WORK/monitor.json" gguf $([ -n "${NOCARD:-}" ] && [ "$(uname)" = Linux ] || echo hf)   # information, not in the verdict
[ -z "${WEB:-}" ] || { kill "$WEB"; echo "WHEEL FETCHED FROM THIS MACHINE: $(grep -cE 'GET /[0-9a-f]{12}/unsloth-' http.log) times"; }; sleep 15; echo "LEFT RUNNING: $(pgrep -f "$WORK/u[hf]" | wc -l | tr -d ' ')"; cp "$WORK/$F"/studio/logs/*.log "$WORK/" 2>/dev/null
[ -n "${KEEP:-}" ] || rm -rf "${WORK:?}/uh" "${WORK:?}/uf" "${WORK:?}/h" "${WORK:?}/t" "${WORK:?}/pw" "${WORK:?}/srv"; echo "THIS DEVICE update $([ "$r1$u1$r2$u2" = 0000 ] && echo PASS || echo FAIL) fresh $([ -n "${NOFRESH:-}" ] && echo "left out" || { [ "$r3$u3" = 00 ] && echo PASS || echo FAIL; }) pages $([ $b = 0 ] && echo PASS || echo FAIL)"
