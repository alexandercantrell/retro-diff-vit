"""made with aid from claude code"""
import torch as ch


class TokenIntervention:
    def __init__(self, model, block, threshold, target="artifacts", probe_block=None):
        self.P = model.num_prefix_tokens
        self.threshold, self.target = threshold, target
        self.mode, self.control, self.mean_vec, self.collect = None, False, None, None
        self.mask = self.top = self.features = None
        self.handles = [model.blocks[block].register_forward_hook(self._after_detector)]
        for b in model.blocks[block + 1:]:
            self.handles.append(b.attn.register_forward_pre_hook(self._knockout, with_kwargs=True))
        if probe_block is not None:
            self.handles.append(model.blocks[probe_block].register_forward_hook(self._keep))

    def _targets(self, x):
        B, N, _ = x.shape
        mask = ch.zeros(B, N, dtype=ch.bool, device=x.device)
        if self.target == "registers":
            mask[:, 1:self.P] = True
        else:
            mask[:, self.P:] = x[:, self.P:].float().norm(dim=-1) > self.threshold
        if self.control:
            normal = ~mask
            normal[:, :self.P] = False
            scores = ch.rand(B, N, device=x.device).masked_fill(~normal, -1.0)
            rank = scores.argsort(dim=1, descending=True).argsort(dim=1)
            mask = rank < mask.sum(dim=1, keepdim=True)
        return mask

    def _after_detector(self, module, inputs, x):
        self.mask = self._targets(x)
        norms = x.float().norm(dim=-1)
        if self.target == "registers":
            self.top = norms[:, 1:self.P].argmax(dim=1) + 1
        else:
            self.top = norms[:, self.P:].argmax(dim=1) + self.P
        if self.collect is not None:
            self.collect[0] += x[self.mask].float().sum(dim=0)
            self.collect[1] += int(self.mask.sum())
        if self.mode == "mean":
            x = x.clone()
            x[self.mask] = self.mean_vec.to(x.dtype)
        return x

    def _knockout(self, module, args, kwargs):
        if self.mode == "knockout":
            bias = ch.zeros(self.mask.shape, device=self.mask.device).masked_fill(self.mask, float("-inf"))
            kwargs["attn_mask"] = bias[:, None, None, :]
        return args, kwargs

    def _keep(self, module, inputs, x):
        self.features = x

    def remove(self):
        for h in self.handles:
            h.remove()
