"""Windows on ARM: run jobs/cpu_matrix.py under an x64 (Prism-emulated) Python.

pyarrow ships no win_arm64 wheel (PyPI 22.0-26.0.1, conda-forge none), so `datasets` -> TRL -> unsloth
cannot install on a native arm64 Python. The x64 stack installs and runs under emulation, which is
the only way unsloth CPU training runs on Windows ARM today. This bootstraps an x64 CPython with uv,
installs torch (+cpu) / transformers / TRL / PEFT / the staged zoo checkout (cwd) / unsloth main,
then forwards every argument to cpu_matrix.py with that interpreter.

    python jobs/cpu_winarm_x64.py --models qwen3_06b --modes sft_lora --out out.json
"""

import os
import platform
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY_REQ = "cpython-3.12-windows-x86_64-none"


def sh(cmd, **kw):
    print("+ " + " ".join(cmd), flush = True)
    return subprocess.run(cmd, check = True, **kw)


def main():
    print(f"host python {sys.version.split()[0]} machine={platform.machine()}", flush = True)
    venv = os.path.join(os.environ.get("RUNNER_TEMP") or os.path.expanduser("~"), "x64venv")
    py = os.path.join(venv, "Scripts", "python.exe")
    if os.path.exists(os.path.join(venv, ".r21_ready")):  # an earlier job step of this leg built it
        return run(py)
    sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
    uv = [sys.executable, "-m", "uv"]
    sh(uv + ["python", "install", PY_REQ])
    sh(uv + ["venv", "--clear", venv, "--python", PY_REQ])
    pip = uv + ["pip", "install", "--python", py]
    sh(pip + ["--index-url", "https://download.pytorch.org/whl/cpu", "torch"])
    sh(pip + ["transformers", "trl", "peft", "accelerate", "datasets", "psutil"])
    sh(pip + ["."])  # the staged zoo checkout
    sh(pip + ["--no-deps", "git+https://github.com/unslothai/unsloth"])
    sh(
        [
            py,
            "-c",
            "import platform, sysconfig, torch; print('x64 python', platform.machine(), sysconfig.get_platform(), "
            "torch.__version__, torch.backends.cpu.get_cpu_capability())",
        ]
    )
    open(os.path.join(venv, ".r21_ready"), "w").close()
    return run(py)


def run(py):
    return subprocess.run([py, "-u", os.path.join(HERE, "cpu_matrix.py"), *sys.argv[1:]]).returncode


if __name__ == "__main__":
    sys.exit(main())
