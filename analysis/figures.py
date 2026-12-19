import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter


ROOT = Path(__file__).resolve().parents[1]

from analysis.constants import (DEIT3_S, LABELS, STRIP_MODELS, HIST_PANELS, SURVEY_MODELS, FAMILY_ORDER, MARKERS)
from utils.metrics import block_ratio, outlier_mask, load_detector


def load_results(models, results_dir, image_set):
    results_dir = Path(results_dir)
    results = {}
    for model in models:
        path = results_dir/f"{model}__{image_set}.npz"
        with np.load(path, allow_pickle=False) as archive:
            results[model] = {
                key: archive[key].copy() for key in archive.files
            }

    return results

def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path,dpi=200,bbox_inches="tight")
    plt.close(fig)

def check_images(results):
    reference_model = next(iter(results))
    reference = np.asarray(results[reference_model]["files"])
    for _, result in results.items():
        files = np.asarray(result["files"])
        if files.shape!=reference.shape or not np.array_equal(files,reference):
            raise ValueError()

def plot_block_ratios(results):
    fig,ax = plt.subplots(figsize=(8,4.8))
    for model, result in results.items():
        ratios = block_ratio(result["norms"])
        blocks = np.arange(len(ratios))
        ax.plot(
            blocks,
            ratios,
            marker='o',
            markersize=3,
            linewidth=1.6,
            label=LABELS.get(model,model),
        )
    ax.set_xlabel("Transformer Block")
    ax.set_ylabel("Maximum / Median Patch-Token Norm")
    ax.set_title("Patch-token norm outliers across transformer depth")
    ax.grid(True,alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig

def plot_norm_hists(results, panels):
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(5.5 * len(panels), 4.2),
        squeeze=False,
    )

    for ax, panel_models in zip(axes[0], panels):
        plotted = False

        for model in panel_models:
            if model not in results:
                continue

            result = results[model]
            norms = result["norms"]

            config = load_detector(str(result.get("base_model", model)))
            block = config["block"]
            threshold = config["threshold"]

            values = norms[block].ravel()
            values = values[np.isfinite(values)]

            ax.hist(
                values,
                bins=np.logspace(np.log10(values.min()),np.log10(values.max()),100),
                histtype="step",
                linewidth=1.7,
                label=LABELS.get(model, model),
            )
            plotted = True

        if threshold is not None:
            ax.axvline(
                threshold,
                linestyle="--",
                color='black',
                linewidth=1.3,
                label=f"Threshold = {threshold:g}",
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([10, 20, 50, 100, 200, 500], labels=["10", "20", "50", "100", "200", "500"])
        ax.set_xlabel("Patch-Token L2 Norm")
        ax.set_ylabel("Patch Tokens")
        ax.grid(True, alpha=0.2)

        if plotted:
            ax.legend(frameon=False, fontsize=8)

        labels = [LABELS.get(m, m) for m in panel_models]
        ax.set_title(" vs ".join(labels))

    fig.tight_layout()
    return fig

def plot_attn_ax(ax,img,attn,grid,outliers=None):
    img = np.asarray(img)
    attn = np.asarray(attn).reshape(-1)
    grid_h, grid_w = map(int,np.asarray(grid).reshape(-1)[:2])
    height, width = img.shape[:2]
    ax.imshow(img.mean(-1) * 0.55, cmap="gray", vmin=0, vmax=255)
    heat = attn.reshape(grid_h,grid_w).astype(float)
    low = np.min(heat)
    high = np.max(heat)
    heat = (heat-low)/(high-low)
    layer = np.zeros((grid_h, grid_w, 4))
    layer[..., :3] = (1.0, 0.45, 0.1)
    layer[..., 3] = heat * 0.9
    ax.imshow(layer, extent=(0, width, height, 0), interpolation="nearest")
    if outliers is not None:
        ys, xs = np.nonzero(np.asarray(outliers,dtype=bool).reshape(grid_h,grid_w))
        ax.scatter((xs+0.5)*width/grid_w,(ys+0.5)*height/grid_h,s=30,facecolors="none",edgecolors="white",linewidths=1)
    ax.set_xlim(0,width)
    ax.set_ylim(height,0)
    ax.set_xticks([])
    ax.set_yticks([])

def plot_attn_fig(results,models,n_images=8,outlier_rings=False):
    models = [model for model in models if model in results]
    check_images({model:results[model] for model in models})
    n_images = min(n_images, *(len(results[model]["show"]) for model in models))
    fig, axes = plt.subplots(
        len(models),
        n_images,
        figsize=(2.2 * n_images, 2.5 * len(models)),
        squeeze=False,
    )

    for row, model in enumerate(models):
        result = results[model]
        if outlier_rings:
            config = load_detector(str(result.get("base_model", model)))
            masks = outlier_mask(result["norms"],config["block"],config["threshold"])
        else:
            masks=None
        grid = result["grid"]

        for col in range(n_images):
            ax = axes[row, col]
            plot_attn_ax(
                ax,
                result["show"][col],
                result["cls_attn"][col],
                grid,
                masks[col] if masks is not None else None,
            )

            if row == 0:
                ax.set_title(f"Image {col + 1}", fontsize=9)

            if col == 0:
                ax.set_ylabel(
                    LABELS.get(model, model),
                    fontsize=9,
                    rotation=90,
                    labelpad=8,
                )

    title = "CLS attention, high-norm tokens circled" if outlier_rings else "CLS attention"
    fig.suptitle(title, y=1.01)
    fig.tight_layout()
    return fig

def plot_figure_survey(results, families):
    available = [
        model for model in SURVEY_MODELS if model in results
    ]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for family in families:
        family_models = [
            model for model in available
            if SURVEY_MODELS[model] == family
        ]

        for j, model in enumerate(family_models):
            x = results[model]["params"] / 1e6
            y = block_ratio(results[model]["norms"]).max()
            ax.scatter(x, y, marker=MARKERS[family], color=f"C{families.index(family)}",
                       s=50, label=family if j == 0 else None)
            ax.annotate(LABELS[model], (x, y), textcoords="offset points",
                        xytext=(5, -12) if model == DEIT3_S else (5, 5), fontsize=8)

    ax.set_xscale("log")
    ax.set_xticks([20, 50, 100, 200, 300], labels=["20", "50", "100", "200", "300"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Parameters (millions)")
    ax.set_ylabel("Peak max / median patch-token norm")
    ax.set_title("Which pretrained ViTs have artifacts")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8)

    return fig

def plot_registers(results):
    fig, (ax_norm, ax_attn) = plt.subplots(1, 2, figsize=(13, 4.5))
    for c, (model, result) in enumerate(results.items()):
        color, label = f"C{c}", LABELS.get(model, model)
        blocks = np.arange(result["norms"].shape[0])
        ax_norm.plot(blocks, result["norms"].max(axis=2).mean(axis=1), "--", color=color, label=f"{label}: max patch")
        has_regs = result["prefix_norms"].shape[2] > 1
        if has_regs:
            ax_norm.plot(blocks, result["prefix_norms"][:, :, 1:].max(axis=2).mean(axis=1), "-", color=color, label=f"{label}: max register")
        if "cls_attn_blocks" in result:
            config = load_detector(str(result.get("base_model", model)))
            mask = outlier_mask(result["norms"], config["block"], config["threshold"])
            ax_attn.plot(blocks, (result["cls_attn_blocks"] * mask).sum(axis=2).mean(axis=1), "--", color=color, label=f"{label}: artifact patches")
            if has_regs:
                ax_attn.plot(blocks, result["cls_attn_prefix_blocks"][:, :, 1:].sum(axis=2).mean(axis=1), "-", color=color, label=f"{label}: registers")
    ax_norm.set_yscale("log")
    ax_norm.set_ylabel("Token L2 norm (mean over images)")
    ax_norm.set_title("Largest patch vs largest register norm")
    ax_attn.set_ylabel("Share of CLS attention")
    ax_attn.set_title("Where CLS attention goes")
    for ax in (ax_norm, ax_attn):
        ax.set_xlabel("Transformer Block")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return fig

def plot_attention_profile(results):
    fig, (ax_top, ax_eff) = plt.subplots(1, 2, figsize=(13, 4.5))
    for c, (model, result) in enumerate(results.items()):
        if "cls_attn_blocks" not in result:
            continue
        a = np.clip(result["cls_attn_blocks"], 1e-12, None)        # (blocks, images, patches)
        a = a / a.sum(axis=2, keepdims=True)
        blocks = np.arange(a.shape[0])
        label = LABELS.get(model, model)
        ax_top.plot(blocks, np.sort(a, axis=2)[:, :, -5:].sum(axis=2).mean(axis=1), "-o", ms=3, color=f"C{c}", label=label)
        ax_eff.plot(blocks, np.exp(-(a * np.log(a)).sum(axis=2)).mean(axis=1), "-o", ms=3, color=f"C{c}", label=label)
    ax_top.set_ylabel("Share of CLS attention on its top-5 patches")
    ax_top.set_title("How concentrated CLS attention is")
    ax_eff.set_ylabel("Effective number of attended patches")
    ax_eff.set_yscale("log")
    ax_eff.set_title("How spread out CLS attention is (196 = uniform)")
    for ax in (ax_top, ax_eff):
        ax.set_xlabel("Transformer Block")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig

FIGURES = [
    "block-profile",
    "norm-histograms",
    "strips",
    "survey",
    "registers",
    "attn-profile"
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-set",default="pets_200")
    parser.add_argument("--results-dir",type=Path,default=ROOT/"results"/"artifacts")
    parser.add_argument("--out-dir",type=Path,default=ROOT/"results"/"figures")
    parser.add_argument("--fig",nargs="+",choices=FIGURES,default=FIGURES)
    parser.add_argument("--outlier-rings",action="store_true")
    parser.add_argument("--models",nargs="+",default=None)
    parser.add_argument("--names",nargs="+",default=None)
    parser.add_argument("--tag",default=None)
    return parser.parse_args()

def main():
    args = parse_args()
    strip_models = args.models or STRIP_MODELS
    hist_panels = [args.models] if args.models else HIST_PANELS
    if args.names:
        LABELS.update(zip(args.models, args.names))
    prefix = f"{args.tag}_" if args.tag else ""

    needed_models = set()
    if "block-profile" in args.fig or "strips" in args.fig or "registers" in args.fig or "attn-profile" in args.fig:
        needed_models.update(strip_models)

    if "norm-histograms" in args.fig:
        for panel in hist_panels:
            needed_models.update(panel)

    if "survey" in args.fig:
        needed_models.update(SURVEY_MODELS)

    results = load_results(sorted(needed_models), args.results_dir, args.image_set)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if "block-profile" in args.fig:
        fig = plot_block_ratios({model: results[model] for model in strip_models})
        save(fig, args.out_dir / f"{prefix}{args.image_set}_block_ratios.png")

    if "norm-histograms" in args.fig:
        fig = plot_norm_hists(results, hist_panels)
        save(fig, args.out_dir / f"{prefix}{args.image_set}_norm_hists.png")

    if "strips" in args.fig:
        fig = plot_attn_fig(results,strip_models,outlier_rings=args.outlier_rings)
        name = "attn_rings" if args.outlier_rings else "attn"
        save(fig, args.out_dir / f"{prefix}{args.image_set}_{name}.png")

    if "registers" in args.fig:
        fig = plot_registers({model: results[model] for model in strip_models})
        save(fig, args.out_dir / f"{prefix}{args.image_set}_registers.png")

    if "attn-profile" in args.fig:
        fig = plot_attention_profile({model: results[model] for model in strip_models})
        save(fig, args.out_dir / f"{prefix}{args.image_set}_attn_profile.png")

    if "survey" in args.fig:
        fig = plot_figure_survey(results, FAMILY_ORDER)
        save(fig, args.out_dir / f"{prefix}{args.image_set}_survey.png")


if __name__ == "__main__":
    main()
