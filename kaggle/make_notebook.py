"""Build a self-contained Kaggle notebook (the project sources are written with %%writefile).

  python kaggle/make_notebook.py
      -> kaggle/step1_bbbc021.ipynb (default grid, one run with tile 256 -> 224)
  python kaggle/make_notebook.py --name step1b_dinov3 --run "256 224 dinov3_s:rgb:pct ..."
  python kaggle/make_notebook.py --name step1c_celldino --celldino --kernel-id user/slug \\
      --run "256 224 celldino_ca:perchannel:pct celldino_hpa:native:pct" \\
      --run "128 128 celldino_cp:native:pct"
      -> kaggle/step1c_celldino/{step1c_celldino.ipynb, kernel-metadata.json} for `kaggle kernels push`

Each --run is "<tile> <size> <model:mode:input> ..." (no configs = extract.py default grid).
--celldino attaches the private Kaggle dataset named by CELLDINO_KAGGLE_DATASET in .env
("<kaggle-user>/cell-dino-weights") and sets CELLDINO_DIR. The weights are never redistributed.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["cpvfm/__init__.py", "cpvfm/data.py", "cpvfm/celldino.py", "cpvfm/openphenom.py", "cpvfm/models.py",
           "cpvfm/remote.py", "calibrate.py", "extract.py", "evaluate.py", "compare.py",
           "fetch_bbbc021.py"]


def _env(key, default):
    """Read one value from the project's .env (not in version control)."""
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(key + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return default


WEIGHTS_DATASET = _env("CELLDINO_KAGGLE_DATASET", "<kaggle-user>/cell-dino-weights")

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="step1_bbbc021")
ap.add_argument("--run", action="append", default=None, help='"<tile> <size> cfg cfg ..."')
ap.add_argument("--celldino", action="store_true")
ap.add_argument("--kernel-id", default=None, help="user/slug; writes kernel-metadata.json")
ap.add_argument("--finetune", nargs="*", default=None, metavar="VARIANT",
                help="physics-informed fine-tuning on CPJUMP1 (finetune_jump.py), e.g. --finetune phys std; "
                     "each variant is then evaluated on BBBC021 with celldino_ca:perchannel:pct")
ap.add_argument("--ft-args", default="", help="extra arguments for finetune_jump.py")
args = ap.parse_args()
runs = [r.split() for r in (args.run or ([] if args.finetune else ["256 224"]))]
if args.finetune:
    args.celldino = True
    SOURCES += ["cpvfm/physics.py", "cpvfm/lora.py", "cpvfm/jump.py", "finetune_jump.py", "leak_probe.py"]
needs_calib = any(len(r) == 2 for r in runs) or any(":plate" in c for r in runs for c in r[2:])

SETUP = '''%cd /kaggle/working
import glob, os, subprocess, urllib.request
import torch
os.makedirs("cpvfm", exist_ok=True)


def run(cmd):
    """Run a shell command, print its output as it comes, stop the notebook if it fails."""
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"command failed (exit code {p.returncode}): {cmd}")


# stop early if the session settings are wrong
assert torch.cuda.is_available(), "No GPU: set Accelerator = GPU T4 in Session options"
try:
    urllib.request.urlopen("https://data.broadinstitute.org/bbbc/BBBC021/BBBC021_v1_moa.csv", timeout=30)
except Exception as e:
    raise RuntimeError("No internet: turn Internet On in Session options") from e
print("GPU:", torch.cuda.get_device_name(0), "| internet ok | torch", torch.__version__)
run("df -h /tmp /kaggle/working")'''

CELLDINO = '''# Cell-DINO weights from the private dataset (FAIR Noncommercial Research License)
hits = glob.glob("/kaggle/input/**/cell_dino_vits8_pretrain_cp-37d20e9c.pth", recursive=True)
assert hits, "Cell-DINO weights not found: attach the private Cell-DINO weights dataset"
os.environ["CELLDINO_DIR"] = os.path.dirname(hits[0])
print("CELLDINO_DIR =", os.environ["CELLDINO_DIR"], os.listdir(os.environ["CELLDINO_DIR"]))'''


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(True)}


def extract_cmd(run, out, extra=""):
    tile, size, cfgs = run[0], run[1], run[2:]
    c = f" --configs {' '.join(cfgs)}" if cfgs else ""
    calib = " --calib /kaggle/working/calib" if needs_calib else ""
    return (f'run("python extract.py --data /tmp/bbbc021 --out {out}{calib} '
            f'--tile {tile} --size {size} --workers 4{c}{extra}")')


attached = f", dataset `{WEIGHTS_DATASET}` attached" if args.celldino else ""
cells = [md(f"""
# CellPaint-VFM: {args.name}

Settings: **Accelerator = GPU T4**, **Internet = On**{attached}.
Run with **Save Version → Save & Run All (Commit)**; `/kaggle/working` keeps embeddings and results.
Steps: fetch the BBBC021 fields used (HTTP range requests, about 16 GB) →
{'per-plate calibration → ' if needs_calib else ''}feature extraction → NSC / NSCB evaluation with all normalisations.
"""), code(SETUP)]
if args.celldino:
    cells.append(code(CELLDINO))
for s in SOURCES:
    body = (ROOT / s).read_text(encoding="utf-8").strip() or "# package marker"  # %%writefile needs a body
    cells.append(code(f"%%writefile {s}\n" + body))
cells += [
    code('run("pip install -q timm tifffile imagecodecs")\n'
         "import timm; print('timm', timm.__version__)"),
    md("Fetch the images (about 11,500 TIFFs). The cell stops if any file is missing."),
    code('run("python fetch_bbbc021.py --data /tmp/bbbc021 --threads 24")\n'
         'run("python extract.py --help > /dev/null")  # imports work'),
]
if needs_calib:
    cells.append(code('run("python calibrate.py --data /tmp/bbbc021 --out /kaggle/working/calib")'))
if args.finetune:
    cells.append(md("Physics-informed LoRA fine-tuning on CPJUMP1 (CC0). A 20-step run first checks the "
                    "pipeline and the speed; the JUMP tile cache is shared by the variants."))
    cells.append(code('run("python finetune_jump.py --variant phys --steps 20 --out /tmp/ft_smoke.pth '
                      f'--cache /tmp/jump_tiles.npz --log /tmp/ft_smoke {args.ft_args}")'))
    for v in args.finetune:
        cells.append(code(f'run("python finetune_jump.py --variant {v} --out /tmp/ca_{v}.pth '
                          f'--cache /tmp/jump_tiles.npz --log /kaggle/working/finetune {args.ft_args}")\n'
                          f'os.environ["CELLDINO_CA_WEIGHTS"] = "/tmp/ca_{v}.pth"\n'
                          f'run("python extract.py --data /tmp/bbbc021 --out /kaggle/working/emb_{v} '
                          f'--tile 256 --size 224 --workers 4 --configs celldino_ca:perchannel:pct")\n'
                          'del os.environ["CELLDINO_CA_WEIGHTS"]\n'
                          f'run("python evaluate.py /kaggle/working/emb_{v}/*.npz --out /kaggle/working/eval_{v}")\n'
                          f'run("python leak_probe.py /kaggle/working/emb_{v}/celldino_ca_perchannel_pct_t256.npz")'))
    cells.append(code("import pandas as pd\n"
                      "for v in " + repr(list(args.finetune)) + ":\n"
                      "    d = pd.read_csv(f'/kaggle/working/eval_{v}/summary.csv')\n"
                      "    print(v); print(d[d.norm.isin(['none', 'tvn_pooled'])].to_string(index=False))"))
if runs:
    cells.append(md("Smoke test on 16 fields per run to check the models and measure the speed."))
cells += [code(extract_cmd(r, f"/tmp/smoke{i}", " --limit 16")) for i, r in enumerate(runs)]
cells += [code(extract_cmd(r, "/kaggle/working/emb")) for r in runs]
if runs:
    cells.append(code('run("python evaluate.py /kaggle/working/emb/*.npz --out /kaggle/working/eval")\n'
                  "import pandas as pd\n"
                  "pd.read_csv('/kaggle/working/eval/summary.csv').sort_values(['norm', 'NSCB'], ascending=False)"))

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                  "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
out_dir = ROOT / "kaggle" / (args.name if args.kernel_id else "")
out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / f"{args.name}.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
if args.kernel_id:
    meta = {"id": args.kernel_id, "title": args.kernel_id.split("/")[1], "code_file": out.name,
            "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [WEIGHTS_DATASET] if args.celldino else [],
            "competition_sources": [], "kernel_sources": []}
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("wrote", out_dir / "kernel-metadata.json")
