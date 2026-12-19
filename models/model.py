import timm
from models.differential_attention import convert_to_differential
from models.slot_attention import convert_to_slot
import torch.nn as nn
import torch as ch
from torch.nn import functional as F

class LoRAQKV(nn.Module):

    def __init__(self,base,rank):
        super().__init__()
        self.base = base
        self.dim = base.out_features//3
        for name in ('q','k'):
            down = nn.Linear(base.in_features,rank,bias=False)
            up = nn.Linear(rank,self.dim,bias=False)
            nn.init.zeros_(up.weight)
            setattr(self,f"{name}_down",down)
            setattr(self,f"{name}_up",up)

    def forward(self,x):
        dq = self.q_up(self.q_down(x))
        dk = self.k_up(self.k_down(x))
        #only q and k, same as diff
        return self.base(x) + F.pad(ch.cat([dq,dk],dim=-1),(0,self.dim))

def build_model(name, img_size, num_classes, variant="baseline",blocks=None,rank=None,lam_init=0.0,lam_tok=False,slot=False,slot_fixed=False,slot_tok=False,checkpoint=None):
    model = timm.create_model(name,pretrained=checkpoint is None,img_size=img_size,num_classes=num_classes)
    if variant == 'diff':
        model = convert_to_differential(model, blocks=blocks, rank=rank, lam_init=lam_init, lam_tok=lam_tok)
    elif rank is not None:
        for i in (range(len(model.blocks)) if blocks is None else blocks):
            model.blocks[i].attn.qkv = LoRAQKV(model.blocks[i].attn.qkv,rank)
    if slot or slot_fixed or slot_tok:
        assert variant != 'diff'
        model = convert_to_slot(model,learned=not slot_fixed,blocks=blocks,slot_tok=slot_tok)
    if checkpoint is not None:
        state = ch.load(checkpoint,map_location='cpu',weights_only=True)
        model.load_state_dict(state["model"])
    return model
