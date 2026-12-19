"""
https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/attention.py
"""

from typing import Optional
import torch.nn as nn
import torch as ch
from timm.layers.attention import Attention, resolve_self_attn_mask, maybe_add_mask
from torch.nn import functional as F
import copy

class DifferentialAttention(nn.Module):

    def __init__(self, attn: Attention, rank: int = None, lam_init=0.0, lam_tok=False):
        super().__init__()
        assert getattr(attn,'gate',None) is None
        for attr in ['qkv','q_norm','k_norm','attn_drop','proj','proj_drop','num_heads','head_dim','scale','attn_dim','norm','fused_attn']:
            setattr(self,attr,getattr(attn,attr))
        self.rank = rank
        self.q2_norm = copy.deepcopy(self.q_norm)
        self.k2_norm = copy.deepcopy(self.k_norm)

        if rank is None:
            self.qk2 = nn.Linear(self.qkv.in_features,2*self.attn_dim)
            with ch.no_grad():
                self.qk2.weight.copy_(self.qkv.weight[:2*self.attn_dim])
                self.qk2.bias.copy_(self.qkv.bias[:2*self.attn_dim])
        else:
            for name in ('q','k'):
                down = nn.Linear(self.qkv.in_features,rank,bias=False)
                up = nn.Linear(rank,self.attn_dim,bias=False)
                nn.init.zeros_(up.weight)
                setattr(self,f"{name}_down",down)
                setattr(self,f"{name}_up",up)

        self.lam_init = lam_init
        self.lam = nn.Parameter(ch.full((self.num_heads,),float(lam_init)))
        self.lam_tok = None
        if lam_tok:
            self.lam_tok = nn.Linear(self.qkv.in_features,self.num_heads,bias=False)
            nn.init.zeros_(self.lam_tok.weight)
        #hook points
        self.a1_map = nn.Identity()
        self.a2_map = nn.Identity()
        self.attn_map = nn.Identity()

    def low_rank_delta(self,x,name):
        return getattr(self,f"{name}_up")(getattr(self,f"{name}_down")(x))

    def forward(self,x:ch.Tensor,attn_mask:Optional[ch.Tensor]=None,is_causal:bool=False):
        B,N,C = x.shape

        lam = self.lam.view(1,-1,1,1)
        if self.lam_tok is not None:
            lam = lam + self.lam_tok(x).transpose(1,2)[...,None]

        #map 1
        qkv1 = self.qkv(x).reshape(B,N,3,self.num_heads,self.head_dim).permute(2,0,3,1,4)
        q1,k1,v = qkv1.unbind(0)

        #map 2
        if self.rank is None:
            qk2 = self.qk2(x).reshape(B,N,2,self.num_heads,self.head_dim).permute(2,0,3,1,4)
            q2,k2 = qk2.unbind(0)
        else:
            to_heads = lambda t: t.reshape(B,N,self.num_heads,self.head_dim).transpose(1,2)
            q2 = q1 + to_heads(self.low_rank_delta(x,"q"))
            k2 = k1 + to_heads(self.low_rank_delta(x,"k"))

        q1,k1 = self.q_norm(q1),self.k_norm(k1)
        q2,k2 = self.q2_norm(q2),self.k2_norm(k2)
        if self.fused_attn:
            kwargs = dict(attn_mask=attn_mask, dropout_p=self.attn_drop.p if self.training else 0., is_causal=is_causal)
            x1 = F.scaled_dot_product_attention(q1, k1, v, **kwargs)
            x2 = F.scaled_dot_product_attention(q2, k2, v, **kwargs)
            x = (x1 - x2 * lam) / (1 - self.lam_init)

        else:
            q1 = q1 * self.scale
            attn1 = q1@k1.transpose(-2,-1)
            attn_bias1 = resolve_self_attn_mask(N,attn1,attn_mask,is_causal)
            attn1 = maybe_add_mask(attn1,attn_bias1)
            attn1 = attn1.softmax(dim=-1)
            attn1 = self.a1_map(attn1)
            attn1 = self.attn_drop(attn1)

            q2 = q2 * self.scale
            attn2 = q2@k2.transpose(-2,-1)
            attn_bias2 = resolve_self_attn_mask(N,attn2,attn_mask,is_causal)
            attn2 = maybe_add_mask(attn2,attn_bias2)
            attn2 = attn2.softmax(dim=-1)
            attn2 = self.a2_map(attn2)
            attn2 = self.attn_drop(attn2)

            attn = (attn1 - attn2 * lam) / (1 - self.lam_init)
            attn = self.attn_map(attn)
            x = attn@v

        x = x.transpose(1,2).reshape(B,N,self.attn_dim)
        x = self.norm(x)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x



def convert_to_differential(model, blocks=None, rank=None, lam_init=0.0, lam_tok=False):
    indices = list(range(len(model.blocks))) if blocks is None else list(blocks)
    ranks = list(rank) if isinstance(rank, (list, tuple)) else [rank] * len(indices)
    for i, r in zip(indices, ranks, strict=True):
        if isinstance(getattr(model.blocks[i], "attn", None), Attention):
            model.blocks[i].attn = DifferentialAttention(model.blocks[i].attn, rank=r, lam_init=lam_init, lam_tok=lam_tok)
    return model
