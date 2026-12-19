from typing import Optional
import torch.nn as nn
import torch as ch
from timm.layers.attention import Attention
from torch.nn import functional as F


class SlotAttention(nn.Module):

    def __init__(self, attn: Attention, learned=True, slot_tok=False):
        super().__init__()
        assert getattr(attn,'gate',None) is None
        for attr in ['qkv','q_norm','k_norm','attn_drop','proj','proj_drop','num_heads','head_dim','scale','attn_dim','norm','fused_attn']:
            setattr(self,attr,getattr(attn,attr))
        if learned:
            self.slot = nn.Parameter(ch.zeros(self.num_heads))
        else:
            self.register_buffer('slot',ch.zeros(self.num_heads))
        self.slot_tok = None
        if slot_tok:
            self.slot_tok = nn.Linear(self.proj.out_features,self.num_heads,bias=False)
            nn.init.zeros_(self.slot_tok.weight)
        self.attn_map = nn.Identity()

    def slot_bias(self,x,dtype):
        B,N,_ = x.shape
        b = self.slot.view(1,-1,1,1).to(dtype).expand(B,-1,N,1)
        if self.slot_tok is not None:
            b = b + self.slot_tok(x).transpose(1,2).unsqueeze(-1).to(dtype)
        return ch.cat([b,b.new_zeros(B,self.num_heads,N,N)],dim=-1)

    def forward(self,x:ch.Tensor,attn_mask:Optional[ch.Tensor]=None,is_causal:bool=False):
        assert attn_mask is None and not is_causal
        B,N,C = x.shape
        q,k,v = self.qkv(x).reshape(B,N,3,self.num_heads,self.head_dim).permute(2,0,3,1,4).unbind(0)
        q,k = self.q_norm(q),self.k_norm(k)
        z = k.new_zeros(B,self.num_heads,1,self.head_dim)
        k,v = ch.cat([z,k],dim=2),ch.cat([z,v],dim=2)
        bias = self.slot_bias(x,q.dtype)
        
        if self.fused_attn:
            x = F.scaled_dot_product_attention(q,k,v,attn_mask=bias,dropout_p=self.attn_drop.p if self.training else 0.)
        else:
            attn = (q*self.scale)@k.transpose(-2,-1) + bias
            attn = attn.softmax(dim=-1)[...,1:]
            attn = self.attn_map(attn)
            attn = self.attn_drop(attn)
            x = attn@v[:,:,1:]

        x = x.transpose(1,2).reshape(B,N,self.attn_dim)
        x = self.norm(x)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def convert_to_slot(model, learned=True, blocks=None, slot_tok=False):
    for i in (range(len(model.blocks)) if blocks is None else blocks):
        if isinstance(model.blocks[i].attn,Attention):
            model.blocks[i].attn = SlotAttention(model.blocks[i].attn,learned=learned,slot_tok=slot_tok)
    return model