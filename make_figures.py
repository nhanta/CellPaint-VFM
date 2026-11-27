"""Figures for the paper (ISBI version and preprint).

fig_cosine.pdf : per-field distance 1 - cos between the embedding of a field under
                 per-plate scaling (or its square root) and under percentile scaling,
                 against two randomly paired fields. Tests the affine prediction.
fig_slope.pdf  : MoA accuracy raw -> pooled TVN for all 18 configurations (Table 2).

Run: python make_figures.py   (writes paper/figs/*.pdf; Vietnamese labels with --vi)
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VI = "--vi" in sys.argv
ROOT = Path(__file__).resolve().parent
EMB = ROOT / "results" / "kaggle_step1"
OUT = ROOT / "paper" / "figs"
OUT.mkdir(parents=True, exist_ok=True)
SUF = "_vi" if VI else ""

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})

T = {
    "plate": ("per-plate $(I-b)/k$", "theo đĩa $(I-b)/k$"),
    "sqrt": ("per-plate, square root", "theo đĩa, căn bậc hai"),
    "rand": ("two random fields", "hai trường nhìn ngẫu nhiên"),
    "xlab": ("1 − cos to the percentile-scaled embedding (log scale)", "1 − cos so với vectơ nhúng co giãn phân vị (thang log)"),
    "left": ("← embedding nearly unchanged", "← vectơ nhúng gần như không đổi"),
    "right": ("as different as two random fields →", "khác như hai trường nhìn ngẫu nhiên →"),
    "dens": ("fraction of fields", "tỉ lệ trường nhìn"),
    "raw": ("Raw", "Thô"),
    "tvn": ("Pooled TVN", "TVN gộp"),
    "acc": ("MoA accuracy (%)", "Độ chính xác MoA (%)"),
    "nat_c": ("natural image, colour", "ảnh tự nhiên, màu"),
    "nat_p": ("natural image, per-channel", "ảnh tự nhiên, từng kênh"),
    "cell": ("cell-specific", "chuyên cho tế bào"),
    "dinov2": ("DINOv2 B/14 per-channel", "DINOv2 B/14 từng kênh"),
}
L = lambda k: T[k][1 if VI else 0]

C_PLATE, C_SQRT, C_RAND = "#1f5fa8", "#d95f02", "#6e6e6e"


def load(p):
    z = np.load(p)
    o = np.argsort(z["row"])
    e = z["emb"][o].astype(np.float64)
    return z["row"][o], e / np.linalg.norm(e, axis=1, keepdims=True)


def fig_cosine():
    cfg = [
        (L("dinov2"), "step1/emb/dinov2_b_perchannel", "step1/emb/dinov2_b_perchannel"),
        ("Cell-DINO CA", "celldino/emb/celldino_ca_perchannel", "celldino_plate/emb/celldino_ca_perchannel"),
        ("Cell-DINO HPA", "celldino/emb/celldino_hpa_native", "celldino_plate/emb/celldino_hpa_native"),
        ("OpenPhenom", "openphenom/emb/openphenom_native", "openphenom/emb/openphenom_native"),
    ]
    rng = np.random.default_rng(0)
    bins = np.logspace(-5, 0, 61)
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.55), sharex=True, sharey=True)
    for ax, (name, base, pl) in zip(axs, cfg):
        r0, a = load(EMB / f"{base}_pct_t256.npz")
        r1, b = load(EMB / f"{pl}_plate_t256.npz")
        r2, c = load(EMB / f"{pl}_plate_sqrt_t256.npz")
        assert (r0 == r1).all() and (r0 == r2).all()
        perm = rng.permutation(len(a))
        keep = perm != np.arange(len(a))
        d = {
            "plate": 1 - (a * b).sum(1),
            "sqrt": 1 - (a * c).sum(1),
            "rand": 1 - (a[keep] * a[perm][keep]).sum(1),
        }
        style = {"plate": (C_PLATE, "-", 1.3), "sqrt": (C_SQRT, "--", 1.1), "rand": (C_RAND, ":", 1.2)}
        for k in ("rand", "sqrt", "plate"):
            x = np.clip(d[k], bins[0], bins[-1])
            h, _ = np.histogram(x, bins=bins, density=False)
            h = h / h.sum()
            col, ls, lw = style[k]
            ax.stairs(h, bins, color=col, linestyle=ls, linewidth=lw, label=L(k),
                      fill=(k == "rand"), alpha=1 if k != "rand" else 0.18)
            if k == "rand":
                ax.stairs(h, bins, color=col, linestyle=ls, linewidth=lw)
            med = np.median(d[k])
            ax.axvline(med, color=col, linestyle=ls, linewidth=0.6, alpha=0.8)
        print(f"{name}: median cos plate {1-np.median(d['plate']):.4f}, sqrt {1-np.median(d['sqrt']):.3f}, random {1-np.median(d['rand']):.3f}")
        ax.set_xscale("log")
        ax.set_xlim(1e-5, 1)
        ax.set_xticks([1e-4, 1e-2, 1])
        ax.set_title(name, pad=3)
        ax.set_yticks([])
    axs[0].set_ylabel(L("dens"))
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=C_PLATE, linestyle="-", linewidth=1.3),
               Line2D([], [], color=C_SQRT, linestyle="--", linewidth=1.1),
               Patch(facecolor=C_RAND, alpha=0.25, edgecolor=C_RAND, linestyle=":", linewidth=1.0)]
    fig.legend(handles, [L("plate"), L("sqrt"), L("rand")], loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0.07, 1, 0.93), w_pad=0.6)
    fig.text(0.5, 0.0, L("xlab"), ha="center", va="bottom", fontsize=8)
    fig.text(0.06, 0.0, L("left"), ha="left", va="bottom", fontsize=7, color="#444444")
    fig.text(0.995, 0.0, L("right"), ha="right", va="bottom", fontsize=7, color="#444444")
    fig.savefig(OUT / f"fig_cosine{SUF}.pdf", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


# Table 2 of the paper (percentile scaling): raw NSC, raw NSCB, TVN NSC, TVN NSCB.
TAB1 = [
    ("ResNet-50", "c", 89.3, 67.4, 92.2, 85.9), ("ResNet-50", "p", 91.3, 76.1, 97.1, 92.4),
    ("DINOv2 S", "c", 90.3, 72.8, 97.1, 91.3), ("DINOv2 S", "p", 96.1, 81.5, 94.2, 91.3),
    ("DINOv2 B", "c", 94.2, 78.3, 94.2, 89.1), ("DINOv2 B", "p", 96.1, 85.9, 95.1, 91.3),
    ("DINOv2 L", "c", 91.3, 73.9, 95.1, 88.0), ("DINOv2 L", "p", 95.1, 85.9, 95.1, 91.3),
    ("DINOv3 S", "c", 91.3, 76.1, 96.1, 90.2), ("DINOv3 S", "p", 95.1, 85.9, 94.2, 91.3),
    ("DINOv3 B", "c", 92.2, 73.9, 96.1, 92.4), ("DINOv3 B", "p", 95.1, 85.9, 95.1, 92.4),
    ("DINOv3 L", "c", 95.1, 80.4, 97.1, 93.5), ("DINOv3 L", "p", 96.1, 87.0, 97.1, 92.4),
    ("Cell-DINO CA", "x", 81.6, 67.4, 97.1, 92.4), ("Cell-DINO HPA", "x", 82.5, 64.1, 96.1, 89.1),
    ("Cell-DINO CP", "x", 68.0, 59.8, 82.5, 72.8), ("OpenPhenom", "x", 60.2, 52.2, 85.4, 76.1),
]


def fig_slope():
    sty = {"c": ("#9a9a9a", "--", "o", L("nat_c")),
           "p": (C_PLATE, "-", "o", L("nat_p")),
           "x": (C_SQRT, "-", "s", L("cell"))}
    fig, axs = plt.subplots(1, 2, figsize=(3.35, 2.15), sharey=True)
    for ax, (title, i0, i1) in zip(axs, (("NSC", 2, 4), ("NSCB", 3, 5))):
        seen = set()
        for row in TAB1:
            col, ls, mk, lab = sty[row[1]]
            ax.plot([0, 1], [row[i0], row[i1]], color=col, linestyle=ls, marker=mk, markersize=2.6,
                    linewidth=0.9, label=None if row[1] in seen else lab, zorder=3 if row[1] == "x" else 2)
            seen.add(row[1])
        ax.set_xticks([0, 1])
        ax.set_xticklabels([L("raw"), L("tvn")])
        ax.set_xlim(-0.75, 1.2)
        ax.set_title(title, pad=3)
        ax.grid(axis="y", linewidth=0.3, color="#dddddd", zorder=0)
    for ax, ys in ((axs[0], (82.0, 68.0, 60.2)), (axs[1], (65.8, 59.8, 52.2))):
        for txt, y in zip(("CA, HPA", "CP", "OpenPhenom"), ys):
            ax.text(-0.07, y, txt, fontsize=5.8, color=C_SQRT, ha="right", va="center")
    axs[0].set_ylabel(L("acc"))
    axs[0].set_ylim(50, 100)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.53, 1.03),
               handlelength=1.6, columnspacing=0.8, fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
    fig.savefig(OUT / f"fig_slope{SUF}.pdf", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


if __name__ == "__main__":
    fig_cosine()
    fig_slope()
    print("written to", OUT)
