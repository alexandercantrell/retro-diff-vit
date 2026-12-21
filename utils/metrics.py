from pathlib import Path

import numpy as np
import yaml

DETECTOR_FILE = Path(__file__).resolve().parents[1] / "configs" / "detector.yaml"


def load_detector(model_name, path=DETECTOR_FILE):
    return yaml.safe_load(Path(path).read_text()).get(model_name)


def outlier_mask(norms, block, threshold):
    return np.asarray(norms)[block] > threshold


def block_ratio(norms):
    norms = np.asarray(norms)
    return norms.max(axis=(1, 2)) / np.median(norms, axis=(1, 2))


def artifact_summary(result, detector):
    block, threshold = detector["block"], detector["threshold"]
    values = result["norms"][block]
    mask = values > threshold
    ratios = block_ratio(result["norms"])
    summary = {
        "outliers_per_image": mask.sum(axis=1).mean(),
        "high_norm_fraction": mask.mean(),
        "separation": (np.percentile(values[mask], 25) / np.percentile(values[~mask], 99)) if mask.any() else np.nan,
        "peak_block_ratio": ratios.max(),
        "detector_block_ratio": ratios[block],
        "cls_attn_on_outliers": (result["cls_attn"] * mask).sum(axis=1).mean(),
        "top1_attn_share": result["cls_attn"].max(axis=1).mean(),
    }
    for key in ("cls_attn_a1", "cls_attn_a2"):
        if key in result:
            summary[f"{key}_on_outliers"] = (result[key] * mask).sum(axis=1).mean()
    if "cls_attn_blocks" in result:
        per_block = (result["cls_attn_blocks"] * mask).sum(axis=2).mean(axis=1)
        summary["cls_attn_on_outliers_max"] = per_block.max()
        summary["cls_attn_on_outliers_max_block"] = per_block.argmax()
        summary["cls_attn_on_outliers_after"] = per_block[block + 1:].mean()
    summary["max_norm_ratio"] = artifact_size(result["norms"], block)
    summary["cls_norm"] = result["prefix_norms"][block][:, 0].mean()
    summary["patch_median_norm"] = np.median(values)
    summary["patch_max_norm"] = values.max()
    if "cls_attn_blocks" in result:
        a = np.clip(result["cls_attn_blocks"][block + 1:], 1e-12, None)
        a = a / a.sum(axis=2, keepdims=True)
        summary["cls_attn_eff_patches_after"] = np.exp(-(a * np.log(a)).sum(axis=2)).mean()
        summary["cls_attn_top5_after"] = np.sort(a, axis=2)[:, :, -5:].sum(axis=2).mean()
        if result["cls_attn_prefix_blocks"].shape[2] > 1:
            summary["cls_attn_on_registers_after"] = result["cls_attn_prefix_blocks"][block + 1:, :, 1:].sum(axis=2).mean()
    prefix = result["prefix_norms"][block]
    if prefix.shape[1] > 1:
        regs = prefix[:, 1:]
        top = regs.argmax(axis=1)
        idx = np.arange(len(regs))
        summary["max_reg_norm"] = regs[idx, top].mean()
        summary["max_reg_attn"] = result["cls_attn_prefix"][:, 1:][idx, top].mean()
        if regs.shape[1] > 1:
            summary["other_regs_norm"] = ((regs.sum(axis=1) - regs[idx, top]) / (regs.shape[1] - 1)).mean()
    return {k: float(v) for k, v in summary.items()}

def artifact_size(norms, block):
    v = np.asarray(norms)[block].astype(np.float64)
    return (v.max(axis=1) / np.median(v, axis=1)).mean()