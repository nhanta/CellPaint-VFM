"""Build the Kaggle notebooks of the fine-tuning controls (new script; older notebooks are not rebuilt).

  python kaggle/make_control_notebooks.py
      -> kaggle/step4_controls_a/   standard augmentations followed by percentile scaling, seeds 0, 1, 2
      -> kaggle/step4_controls_b1/  re-imaging with one step only: thin, blur, xtalk (seed 0)
      -> kaggle/step4_controls_b2/  re-imaging with one step only: illum, camera (seed 0)
  python kaggle/make_control_notebooks.py step4_controls_a   builds only the named notebook(s)

All runs use finetune_controls.py on the original training set (8 plates, 96 fields per plate), data
seed 0, 1500 steps, the validation split by field (5 %) and the held-out plate BR00117011, i.e. the
settings of E0 in step3_ablation_a and step3_ablation_c, with which they are compared.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "kaggle/step2_finetune_s1/step2_finetune_s1.ipynb"
SOURCES = ["cpvfm/__init__.py", "cpvfm/data.py", "cpvfm/celldino.py", "cpvfm/openphenom.py", "cpvfm/models.py",
           "cpvfm/remote.py", "calibrate.py", "extract.py", "evaluate.py", "compare.py", "fetch_bbbc021.py",
           "cpvfm/physics.py", "cpvfm/lora.py", "cpvfm/jump.py", "finetune_jump.py", "finetune_jump_v2.py",
           "finetune_controls.py", "leak_probe.py"]

RUNS = {  # notebook -> [(view, seed)]
    "step4_controls_a": [("std_rescale", 0), ("std_rescale", 1), ("std_rescale", 2)],
    "step4_controls_b1": [("thin", 0), ("blur", 0), ("xtalk", 0)],
    "step4_controls_b2": [("illum", 0), ("camera", 0)],
}
ONLY = [a for a in sys.argv[1:] if not a.startswith("--")]


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


tpl = json.loads(TEMPLATE.read_text(encoding="utf-8"))
user = json.loads((TEMPLATE.parent / "kernel-metadata.json").read_text(encoding="utf-8"))["id"].split("/")[0]
setup_run, setup_weights = ("".join(tpl["cells"][i]["source"]) for i in (1, 2))

for name, runs in RUNS.items():
    if ONLY and name not in ONLY:
        continue
    cells = [md(f"# CellPaint-VFM: {name}\n\n"
                "Controls of the fine-tuning with re-imaged tiles (finetune_controls.py).\n"
                "Settings: **Accelerator = GPU T4**, **Internet = On**, the private Cell-DINO weights dataset attached.\n"
                "Runs: " + ", ".join(f"{v} seed {s}" for v, s in runs) + ".\n"),
             code(setup_run), code(setup_weights)]
    for s in SOURCES:
        body = (ROOT / s).read_text(encoding="utf-8")
        cells.append(code(f"%%writefile {s}\n" + (body if body.strip() else "# package marker\n")))
    cells.append(code('run("pip install -q timm tifffile imagecodecs")\nimport timm; print("timm", timm.__version__)'))
    cells.append(md("Fetch the BBBC021 images used for evaluation (the cell stops if any file is missing)."))
    cells.append(code('run("python fetch_bbbc021.py --data /tmp/bbbc021 --threads 24")\n'
                      'run("python extract.py --help > /dev/null")'))
    cells.append(md("20-step check of every view of this notebook on a small cache."))
    smoke = ""
    for v in dict.fromkeys(v for v, _ in runs):
        smoke += (f'run("python finetune_controls.py --view {v} --tag smoke_{v} --plates original8 --fields-per-plate 4 '
                  '--steps 20 --val-every 10 --val-plate-fields 4 --cache-dir /tmp/jump_smoke '
                  '--val-plate-dir /tmp/jump_smoke_vp --out /tmp/ft_smoke.pth --log /tmp/ft_smoke")\n')
    cells.append(code(smoke + 'run("rm -rf /tmp/jump_smoke /tmp/jump_smoke_vp /tmp/ft_smoke.pth")'))
    for view, seed in runs:
        key = f"{view}_s{seed}"
        cells.append(code(
            f'run("python finetune_controls.py --view {view} --tag {view} --plates original8 --fields-per-plate 96 '
            f'--seed {seed} --data-seed 0 --cache-dir /tmp/jump_E0 --val-plate-dir /tmp/jump_valplate '
            f'--out /tmp/ca_{key}.pth --log /kaggle/working/controls")\n'
            f'os.environ["CELLDINO_CA_WEIGHTS"] = "/tmp/ca_{key}.pth"\n'
            f'run("python extract.py --data /tmp/bbbc021 --out /kaggle/working/emb_{key} --tile 256 --size 224 '
            f'--workers 4 --configs celldino_ca:perchannel:pct")\n'
            f'del os.environ["CELLDINO_CA_WEIGHTS"]\n'
            f'run("python evaluate.py /kaggle/working/emb_{key}/*.npz --out /kaggle/working/eval_{key}")\n'
            f'run("python leak_probe.py /kaggle/working/emb_{key}/celldino_ca_perchannel_pct_t256.npz")\n'
            f'run("rm -f /tmp/ca_{key}.pth")\n'))
    cells.append(code("import glob, json, pandas as pd\n"
                      "for f in sorted(glob.glob('/kaggle/working/eval_*/summary.csv')):\n"
                      "    d = pd.read_csv(f); print(f); print(d[d.norm.isin(['none', 'tvn_pooled'])].to_string(index=False))\n"
                      "for f in sorted(glob.glob('/kaggle/working/controls/history_*.json')):\n"
                      "    h = json.load(open(f)); print(f, h['n_fields'], h['n_tiles'], h['history'][-1])\n"))
    nb = {"cells": cells, "metadata": tpl["metadata"], "nbformat": tpl["nbformat"], "nbformat_minor": tpl["nbformat_minor"]}
    out = ROOT / "kaggle" / name
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / f"{name}.ipynb").exists() or "--force" in sys.argv, f"{out} exists"
    (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = json.loads((TEMPLATE.parent / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta.update({"id": f"{user}/cpvfm-{name.replace('_', '-')}", "title": f"cpvfm-{name.replace('_', '-')}",
                 "code_file": f"{name}.ipynb"})
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("wrote", out, len(cells), "cells")
