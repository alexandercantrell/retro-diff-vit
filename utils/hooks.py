import numpy as np
import torch as ch

ATTN_KEYS = ["cls_attn", "cls_attn_prefix", "cls_attn_a1", "cls_attn_a1_prefix", "cls_attn_a2", "cls_attn_a2_prefix"]

def register_hooks(model, store):
    P = model.num_prefix_tokens
    handles = []

    def make_norm_hook(i):
        def hook(module, inputs, output):
            norms = output.norm(dim=-1).float()
            store["norms"][i].append(norms[:, P:].cpu())
            store["prefix_norms"][i].append(norms[:, :P].cpu())
        return hook

    def make_cls_hook(key, i):
        def hook(module, inputs, output):
            store[key][i].append(output[:, :, 0, P:].mean(dim=1).float().cpu())
            store[f"{key}_prefix"][i].append(output[:, :, 0, :P].mean(dim=1).float().cpu())
        return hook

    for i, block in enumerate(model.blocks):
        handles.append(block.register_forward_hook(make_norm_hook(i)))
        attn = block.attn
        final_map = getattr(attn, "attn_map", attn.attn_drop)
        handles.append(final_map.register_forward_hook(make_cls_hook("cls_attn", i)))
        for key, point in [("cls_attn_a1", "a1_map"), ("cls_attn_a2", "a2_map")]:
            if hasattr(attn, point):
                handles.append(getattr(attn, point).register_forward_hook(make_cls_hook(key, i)))
    return handles

@ch.inference_mode()
def measure(model, loader, device):
    model.eval()
    store = {key: [[] for _ in model.blocks] for key in ["norms", "prefix_norms", *ATTN_KEYS]}
    was_fused = [block.attn.fused_attn for block in model.blocks]
    for block in model.blocks:
        block.attn.fused_attn = False
    handles = register_hooks(model, store)
    try:
        for x, _ in loader:
            model(x.to(device))
    finally:
        for h in handles:
            h.remove()
        for block, fused in zip(model.blocks, was_fused):
            block.attn.fused_attn = fused
    result = {
        "norms": np.stack([ch.cat(b).numpy() for b in store["norms"]]),
        "prefix_norms": np.stack([ch.cat(b).numpy() for b in store["prefix_norms"]]),
    }
    for key in ATTN_KEYS:
        if all(store[key]):
            per_block = np.stack([ch.cat(b).numpy() for b in store[key]])
            result[f"{key}_blocks"] = per_block
            result[key] = per_block[-1]
    return result
