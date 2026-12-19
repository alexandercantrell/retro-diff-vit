import sys

import torch as ch
from tqdm import tqdm
from collections import defaultdict
from utils.losses import forward_with_penalty

def train_one_epoch(model, loader, optimizer, scheduler, criterion, device, epoch=0, clip_norm=1.0,pen_weight=0.0,pen_blocks=None):
    model.train()
    sums = defaultdict(lambda: ch.zeros((),device=device))
    n_batches = 0

    pbar = tqdm(loader, desc=f"epoch {epoch}", leave=False, disable=not sys.stdout.isatty())
    for x, y in pbar:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with ch.autocast(device.type, dtype=ch.bfloat16):
            if pen_weight:
                logits,pen = forward_with_penalty(model,x,pen_blocks)
            else:
                logits,pen = model(x),None
            ce = criterion(logits, y)
            loss = ce if pen is None else ce + pen_weight*pen
        loss.backward()
        ch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        sums['loss']+=loss.detach()
        sums['ce']+=ce.detach()
        if pen is not None:
            sums['norm']+=pen.detach()
        n_batches += 1
        pbar.set_postfix(avg_loss=f"{(sums['loss'] / n_batches).item():.3f}")

    return {name:(value/max(1,n_batches)).item() for name, value in sums.items()}
