
import sys

import torch as ch
from tqdm import tqdm


@ch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()
    correct = ch.zeros((), device=device)
    total_loss = ch.zeros((), device=device)
    n = 0
    pbar = tqdm(loader, desc="eval", leave=False, disable=not sys.stdout.isatty())
    for x, y in pbar:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with ch.autocast(device.type, dtype=ch.bfloat16):
            logits = model(x)
        total_loss += criterion(logits.float(), y) * len(y)
        correct += (logits.argmax(dim=1) == y).sum()
        n += len(y)
    return (correct / n).item(), (total_loss / n).item()
