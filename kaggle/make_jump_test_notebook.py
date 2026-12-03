"""Build the Kaggle notebook of the second test set (CPJUMP1 plates not used for fine-tuning).

  python kaggle/make_jump_test_notebook.py   ->  kaggle/step5_jump_test/

1. Fine-tune with re-imaged tiles and with standard augmentations: finetune_jump_v2.py, setting E0
   (the 8 original plates, 96 fields per plate, seed 0, data seed 0), the same runs as
   step3_ablation_a (E0 phys) and step3_ablation_c (E0 std).
2. Embed 9 CPJUMP1 compound plates that none of the fine-tuning runs of the paper used for training,
   2 sites per well, with the frozen model and the two fine-tuned models (extract_jump.py).
   A549 48 h: BR00117015, BR00117016, BR00117017, BR00117019; U2OS 24 h: BR00117024, BR00117025,
   BR00117026; U2OS 48 h: BR00117012, BR00117013. BR00117011 is left out because the E0 runs
   monitor their validation loss on it.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "kaggle/step2_finetune_s1/step2_finetune_s1.ipynb"
NAME = "step5_jump_test"
SOURCES = ["cpvfm/__init__.py", "cpvfm/data.py", "cpvfm/celldino.py", "cpvfm/physics.py", "cpvfm/lora.py",
           "cpvfm/jump.py", "finetune_jump.py", "finetune_jump_v2.py", "extract_jump.py"]
PLATES = "BR00117012,BR00117024,BR00117015,BR00117013,BR00117025,BR00117016,BR00117026,BR00117017,BR00117019"


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


tpl = json.loads(TEMPLATE.read_text(encoding="utf-8"))
user = json.loads((TEMPLATE.parent / "kernel-metadata.json").read_text(encoding="utf-8"))["id"].split("/")[0]
setup_run, setup_weights = ("".join(tpl["cells"][i]["source"]) for i in (1, 2))
cells = [md(f"# CellPaint-VFM: {NAME}\n\nSecond test set: CPJUMP1 compound plates not used for fine-tuning.\n"
            "Settings: **Accelerator = GPU T4**, **Internet = On**, the private Cell-DINO weights dataset attached.\n"),
         code(setup_run), code(setup_weights)]
for s in SOURCES:
    body = (ROOT / s).read_text(encoding="utf-8")
    cells.append(code(f"%%writefile {s}\n" + (body if body.strip() else "# package marker\n")))
cells.append(code('run("pip install -q timm tifffile imagecodecs")\nimport timm; print("timm", timm.__version__)'))
cells.append(md("Check of the extraction on 4 fields with the released weights."))
cells.append(code(f'run("python extract_jump.py --plates BR00117012 --models frozen= --limit 4 --out /tmp/jemb_smoke")\n'
                  'run("rm -rf /tmp/jemb_smoke")'))
for variant in ("phys", "std"):
    cells.append(code(
        f'run("python finetune_jump_v2.py --variant {variant} --tag E0 --plates original8 --fields-per-plate 96 '
        f'--seed 0 --data-seed 0 --cache-dir /tmp/jump_E0 --val-plate-dir /tmp/jump_valplate '
        f'--out /tmp/ca_{variant}.pth --log /kaggle/working/finetune")\n'))
cells.append(code('run("rm -rf /tmp/jump_E0 /tmp/jump_valplate")  # free disk\n'
                  f'run("python extract_jump.py --plates {PLATES} --sites 1,5 '
                  '--models frozen= reimaging=/tmp/ca_phys.pth standard=/tmp/ca_std.pth --out /kaggle/working/jump_emb")\n'
                  'run("rm -f /tmp/ca_phys.pth /tmp/ca_std.pth")\n'))
cells.append(code("import glob, json\n"
                  "for f in sorted(glob.glob('/kaggle/working/finetune/history_*.json')):\n"
                  "    h = json.load(open(f)); print(f, h['history'][-1])\n"
                  "print(sorted(glob.glob('/kaggle/working/jump_emb/*/*.npz')))\n"))
nb = {"cells": cells, "metadata": tpl["metadata"], "nbformat": tpl["nbformat"], "nbformat_minor": tpl["nbformat_minor"]}
out = ROOT / "kaggle" / NAME
out.mkdir(parents=True, exist_ok=True)
(out / f"{NAME}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
meta = json.loads((TEMPLATE.parent / "kernel-metadata.json").read_text(encoding="utf-8"))
meta.update({"id": f"{user}/cpvfm-{NAME.replace('_', '-')}", "title": f"cpvfm-{NAME.replace('_', '-')}",
             "code_file": f"{NAME}.ipynb"})
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print("wrote", out, len(cells), "cells")
