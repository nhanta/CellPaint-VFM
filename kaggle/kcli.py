"""Run the Kaggle CLI with the token from the project's .env (KAGGLE_API_TOKEN), never printing it.

  python kaggle/kcli.py [--kaggle PATH_TO_kaggle.exe] <kaggle arguments...>
  e.g. python kaggle/kcli.py kernels status <kaggle-user>/cpvfm-step1c-celldino
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    args = sys.argv[1:]
    exe = shutil.which("kaggle")
    if args[:1] == ["--kaggle"]:
        exe, args = args[1], args[2:]
    if not exe:
        sys.exit("kaggle CLI not found: pip install kaggle, or pass --kaggle <path>")
    env = dict(os.environ)
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    token = env.get("KAGGLE_API_TOKEN", "")
    if not token:
        sys.exit("KAGGLE_API_TOKEN missing in .env")
    p = subprocess.run([exe] + args, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    sys.stdout.write((p.stdout + p.stderr).replace(token, "***"))
    sys.exit(p.returncode)


if __name__ == "__main__":
    main()
