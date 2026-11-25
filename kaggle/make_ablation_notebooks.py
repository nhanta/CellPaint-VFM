"""Build the two Kaggle notebooks of the data-size and diversity ablation (new script).

  python kaggle/make_ablation_notebooks.py
      -> kaggle/step3_ablation_a/  E0, E1, E2 (8 original plates; 96, 192, 288 fields per plate), phys
      -> kaggle/step3_ablation_b/  E3 (23 compound plates, 100 fields per plate), phys and std
      -> kaggle/step3_ablation_c/  E0 std (control on the original set, same validation split)
  python kaggle/make_ablation_notebooks.py step3_ablation_c   builds only the named notebook(s)

All runs: seed 0, data seed 0, 1500 steps, validation split by field (5 %) and the held-out plate
BR00117011 (U2OS, 48 h, no anomaly flag). The published notebooks (step2_*) and finetune_jump.py
are not modified; the existing step2 notebook is only read as a template for the set-up cells.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "kaggle/step2_finetune_s1/step2_finetune_s1.ipynb"
SOURCES = ["cpvfm/__init__.py", "cpvfm/data.py", "cpvfm/celldino.py", "cpvfm/openphenom.py", "cpvfm/models.py",
           "cpvfm/remote.py", "calibrate.py", "extract.py", "evaluate.py", "compare.py", "fetch_bbbc021.py",
           "cpvfm/physics.py", "cpvfm/lora.py", "cpvfm/jump.py", "finetune_jump.py", "finetune_jump_v2.py",
           "leak_probe.py"]

RUNS = {
    "step3_ablation_a": [
        ("E0", "phys", "--plates original8 --fields-per-plate 96"),
        ("E1", "phys", "--plates original8 --fields-per-plate 192"),
        ("E2", "phys", "--plates original8 --fields-per-plate 288"),
    ],
    "step3_ablation_b": [
        ("E3", "phys", "--plates all --fields-per-plate 100"),
        ("E3", "std", "--plates all --fields-per-plate 100"),
    ],
    # 2026-11-25: control on the original set with the same validation split as E0-E3
    "step3_ablation_c": [
        ("E0", "std", "--plates original8 --fields-per-plate 96"),
    ],
}
ONLY = [a for a in __import__("sys").argv[1:] if not a.startswith("--")]  # build only these notebooks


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
                "Data-size and diversity ablation of the physics-informed fine-tuning (finetune_jump_v2.py).\n"
                "Settings: **Accelerator = GPU T4**, **Internet = On**, the private Cell-DINO weights dataset attached.\n"
                "Runs: " + ", ".join(f"{t} {v}" for t, v, _ in runs) + ".\n"),
             code(setup_run), code(setup_weights)]
    for s in SOURCES:
        body = (ROOT / s).read_text(encoding="utf-8")
        cells.append(code(f"%%writefile {s}\n" + (body if body.strip() else "# package marker\n")))  # empty cell body fails
    cells.append(code('run("pip install -q timm tifffile imagecodecs")\nimport timm; print("timm", timm.__version__)'))
    cells.append(md("Fetch the BBBC021 images used for evaluation (the cell stops if any file is missing)."))
    cells.append(code('run("python fetch_bbbc021.py --data /tmp/bbbc021 --threads 24")\n'
                      'run("python extract.py --help > /dev/null")'))
    cells.append(md("20-step check of the pipeline on a small cache."))
    cells.append(code('run("python finetune_jump_v2.py --variant phys --tag smoke --plates original8 --fields-per-plate 4 '
                      '--steps 20 --val-every 10 --val-plate-fields 4 --cache-dir /tmp/jump_smoke '
                      '--val-plate-dir /tmp/jump_smoke_vp --out /tmp/ft_smoke.pth --log /tmp/ft_smoke")\n'
                      'run("rm -rf /tmp/jump_smoke /tmp/jump_smoke_vp /tmp/ft_smoke.pth")'))
    last = {t: i for i, (t, _, _) in enumerate(runs)}  # index of the last run that uses each cache
    for i, (tag, variant, opts) in enumerate(runs):
        key = f"{tag}_{variant}"
        last_use = last[tag] == i
        src = (f'run("python finetune_jump_v2.py --variant {variant} --tag {tag} {opts} --seed 0 --data-seed 0 '
               f'--cache-dir /tmp/jump_{tag} --val-plate-dir /tmp/jump_valplate --out /tmp/ca_{key}.pth '
               f'--log /kaggle/working/ablation")\n'
               f'os.environ["CELLDINO_CA_WEIGHTS"] = "/tmp/ca_{key}.pth"\n'
               f'run("python extract.py --data /tmp/bbbc021 --out /kaggle/working/emb_{key} --tile 256 --size 224 '
               f'--workers 4 --configs celldino_ca:perchannel:pct")\n'
               f'del os.environ["CELLDINO_CA_WEIGHTS"]\n'
               f'run("python evaluate.py /kaggle/working/emb_{key}/*.npz --out /kaggle/working/eval_{key}")\n'
               f'run("python leak_probe.py /kaggle/working/emb_{key}/celldino_ca_perchannel_pct_t256.npz")\n'
               f'run("rm -f /tmp/ca_{key}.pth")\n')
        if last_use:
            src += f'run("rm -rf /tmp/jump_{tag}")  # free disk for the next configuration\n'
        cells.append(code(src))
    cells.append(code("import glob, json, pandas as pd\n"
                      "for f in sorted(glob.glob('/kaggle/working/eval_*/summary.csv')):\n"
                      "    d = pd.read_csv(f); print(f); print(d[d.norm.isin(['none', 'tvn_pooled'])].to_string(index=False))\n"
                      "for f in sorted(glob.glob('/kaggle/working/ablation/history_*.json')):\n"
                      "    h = json.load(open(f)); print(f, h['n_fields'], h['n_tiles'], h['history'][-1])\n"))
    nb = {"cells": cells, "metadata": tpl["metadata"], "nbformat": tpl["nbformat"], "nbformat_minor": tpl["nbformat_minor"]}
    out = ROOT / "kaggle" / name
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / f"{name}.ipynb").exists() or "--force" in __import__("sys").argv, f"{out} exists"
    (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = json.loads((TEMPLATE.parent / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta.update({"id": f"{user}/cpvfm-{name.replace('_', '-')}", "title": f"cpvfm-{name.replace('_', '-')}",
                 "code_file": f"{name}.ipynb"})
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("wrote", out, len(cells), "cells")
