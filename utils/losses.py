def norm_penalty(feats):
    n = [x.float().norm(dim=-1) for x in feats]
    return sum((v/v.median(dim=1,keepdim=True).values.detach()).topk(5,dim=1).values.mean()-1 for v in n)/len(n)


def forward_with_penalty(model,x,blocks):
    final,feats = model.forward_intermediates(x,indices=blocks,output_fmt='NLC')
    return model.forward_head(final),norm_penalty(feats)