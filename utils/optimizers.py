from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from torch.optim import AdamW

NEW_PARTS = {"qk2", "q_down", "q_up", "k_down", "k_up", "q2_norm", "k2_norm", "lam", "lam_tok", "slot", "slot_tok", "reg_token"}

def set_freezing(model,level,unfrozen_blocks=None):
    for name, param in model.named_parameters():
        parts = set(name.split("."))
        is_new = bool(parts & NEW_PARTS)
        is_head = name.startswith("head.")
        is_attn = "attn" in parts
        in_allowed_block = unfrozen_blocks is None or (name.startswith("blocks.") and int(name.split(".")[1]) in unfrozen_blocks)
        if level==0: train = is_new or is_head
        elif level == 1: train = is_new or is_head or (is_attn and in_allowed_block)
        elif level == 2: train = is_new or is_head or in_allowed_block
        else: raise ValueError()
        param.requires_grad_(train)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total

def param_groups(model,lr,lam_lr,weight_decay=0.05):
    lam, no_decay, decay = [],[],[]
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        last = name.split('.')[-1]
        if last in ('lam','slot'):
            lam.append(param)
        elif param.ndim <= 1 or last in {'cls_token','pos_embed','reg_token'}:
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params":decay, "lr": lr, "weight_decay": weight_decay},
        {"params":no_decay,"lr":lr,"weight_decay":0.0},
        {"params":lam,"lr":lam_lr,"weight_decay":0.0}
    ]
    return [g for g in groups if g["params"]]


def build_optimizer(model,lr,lam_lr,weight_decay=0.05):
    return AdamW(param_groups(model,lr,lam_lr,weight_decay),betas=(0.9,0.99))

def build_scheduler(optimizer, total_steps, warmup_steps):
    warmup = LinearLR(optimizer, start_factor=1 / warmup_steps, end_factor=1.0, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=0.0)
    return SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_steps])
