# Can Differential Attention Remove Artifacts in Vision Transformers?

Pretrained ViTs put a few high-norm "artifact" tokens on background patches, and the CLS token attends to them
instead of the object. We retrofit differential attention (a second attention map subtracted with a learned
per-head lambda) into pretrained timm ViTs, and compare it against LoRA alone and against a softmax with an
"attend to nothing" slot (learned logit b per head, optionally plus a per-token term, or b fixed at 0 = softmax +1),
with and without a norm penalty.

## Repository

| Path | What it does |
|---|---|
| `models/differential_attention.py` | Differential attention retrofit: second map from a full Q/K copy or LoRA on Q/K; lambda per head (optional per-token lambda, `lam_tok`) |
| `models/slot_attention.py` | Softmax with an extra zero key / zero value; logit b per head, learned or fixed at 0, optionally + a per-token term (`slot_tok`) |
| `models/model.py` | `build_model`: timm backbone + diff attention, or LoRA on Q/K (`LoRAQKV`), + optional slot |
| `utils/losses.py` | Norm penalty: top-5 token norm / median, blocks from the detector block on |
| `utils/optimizers.py` | Freezing levels L0-L2, parameter groups, warmup + cosine schedule |
| `utils/data.py` | Pets, CIFAR-100, Imagenette, Tiny ImageNet, COCO loaders, splits, transforms |
| `utils/hooks.py`, `utils/metrics.py` | Per-block patch norms and CLS attention; artifact detector and summaries |
| `utils/interventions.py` | Knockout / mean-swap / probe on artifact tokens (sink vs memory) |
| `train/` | One training epoch (with the penalty when on), evaluation |
| `training.py` | Train one run from a config + overrides |
| `evaluation.py` | `--mode measure` (maps, norms, artifact summary), `--mode sinkmem` |
| `analysis/figures.py` | Attention maps with artifact rings, norm histograms, block profiles |
| `analysis/quant.py` | 8-bit check: simulated W8A8 post-training quantization (int8 weights per output channel, static per-tensor min-max activation ranges, residual stream included) |
| `analysis/maps.py` | Poster tables: map scores (share on the pet, IoU, AUROC; Pets and COCO), artifact size, accuracy, 8-bit loss, b and lambda, per model, arm and seed |
| `scripts/make_eval_sets.py` | Fixed image lists in `eval_sets/` |
| `scripts/run_final.sh` | Every training run used in the poster |
| `configs/<model>/<dataset>.yaml` | Per-model settings; `configs/detector.yaml` = detector block and norm threshold per model |
| `splits/` | Fixed train / validation splits |

## Environment

Python 3.11, torch 2.14.1, torchvision 0.29.1, timm 1.0.30, scikit-learn 1.9.1, numpy 2.4.6, pyyaml 6.0.3,
pillow 12.3.0, matplotlib, tqdm. Install with `pip install -r requirements.txt`. One 12 GB GPU is enough for
every run (ViT-L runs use batch size 16).

Pretrained weights download automatically through timm:
`vit_small_patch16_224.augreg_in21k_ft_in1k`, `vit_base_patch16_224.augreg_in21k_ft_in1k`,
`vit_large_patch16_224.augreg_in21k_ft_in1k`, `vit_large_patch14_clip_quickgelu_224.openai`,
`vit_large_patch14_dinov2.lvd142m`.

## Data

Everything lives under `~/data/difftrans` (`DATA_ROOT` in `utils/data.py`).

| Dataset | Link | Folder |
|---|---|---|
| Oxford-IIIT Pets | https://www.robots.ox.ac.uk/~vgg/data/pets/ (`images.tar.gz`, `annotations.tar.gz`) | `oxford-pets/oxford-iiit-pet/{images,annotations}` |
| CIFAR-100 | https://www.cs.toronto.edu/~kriz/cifar.html (`cifar-100-python.tar.gz`) | `cifar100/cifar-100-python` |
| Imagenette (320 px) | https://github.com/fastai/imagenette (`imagenette2-320.tgz`) | `imagenette/imagenette2-320` |
| Tiny ImageNet | http://cs231n.stanford.edu/tiny-imagenet-200.zip | `tiny-imagenet/tiny-imagenet-200` |
| COCO 2017 val | https://cocodataset.org/#download (`val2017.zip`, `annotations_trainval2017.zip`) | `coco/val2017`, `coco/annotations/instances_val2017.json` |

```bash
D=~/data/difftrans
mkdir -p $D/cifar100 $D/oxford-pets/oxford-iiit-pet $D/imagenette $D/tiny-imagenet $D/coco
wget -qO- https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz | tar xz -C $D/oxford-pets/oxford-iiit-pet
wget -qO- https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz | tar xz -C $D/oxford-pets/oxford-iiit-pet
wget -qO- https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz | tar xz -C $D/cifar100
wget -qO- https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz | tar xz -C $D/imagenette
wget -q http://cs231n.stanford.edu/tiny-imagenet-200.zip && unzip -q tiny-imagenet-200.zip -d $D/tiny-imagenet
wget -q http://images.cocodataset.org/zips/val2017.zip && unzip -q val2017.zip -d $D/coco
wget -q http://images.cocodataset.org/annotations/annotations_trainval2017.zip && unzip -q annotations_trainval2017.zip -d $D/coco
```

## Reproducing the results

**1. Image lists** (already in `eval_sets/`; to recreate them):
```bash
python -m scripts.make_eval_sets                          # 200 images per dataset
python -m scripts.make_eval_sets --datasets pets --n 3669 # full Pets test set
python -m scripts.make_eval_sets --datasets coco --n 1000 # COCO, 200 per object-count bin
```

**2. Training.** One run:
```bash
python training.py --config configs/augreg_s/pets.yaml --variant diff --rank 32 --seed 0 --set epochs=10 aux_norm=0.06
```
All runs (122 runs, about 9 h on one 12 GB GPU, about 83 GB of checkpoints):
```bash
bash scripts/run_final.sh          # writes runs/final/<run>/
```

| Arm | Flags |
|---|---|
| Head only | `--variant baseline` |
| LoRA on Q/K | `--variant baseline --rank r` |
| Learned slot | `--variant baseline --rank r --set slot=true` |
| Fixed +1 slot (softmax +1) | `--variant baseline --rank r --set slot_fixed=true` |
| Per-token slot (logit b + w<sup>T</sup>x<sub>i</sub> for token i) | `--variant baseline --rank r --set slot_tok=true` |
| Diff attention (LoRA second map) | `--variant diff --rank r` |
| Diff attention (full Q/K copy) | `--variant diff` |
| Per-token lambda | `--variant diff --rank r --set lam_tok=true` |
| Norm penalty | add `aux_norm=0.06` to `--set` |

Each run folder holds `config.yaml`, `log.csv` (loss, penalty, accuracy, mean lambda per epoch), `lambdas.npy` (diff runs),
`best.pt` and `results.yaml` (test accuracy). Run names follow
`{model}_{dataset}_{variant}[-lora{r}][-pn{weight}][-slot][-slot_fixed][-slot_tok][-lam_tok]_L{level}_s{seed}`.

**3. Measurement** (attention maps, token norms, artifact summary):
```bash
python evaluation.py --mode measure --runs runs/final/*_pets_* \
    --eval-sets eval_sets/pets_3669.json eval_sets/coco_1000.json eval_sets/pets_200.json --out-dir results/final
python evaluation.py --mode measure --runs runs/final/*_cifar100_* --eval-sets eval_sets/cifar100_200.json --out-dir results/final_cifar100
python evaluation.py --mode measure --pretrained vit_small_patch16_224.augreg_in21k_ft_in1k vit_base_patch16_224.augreg_in21k_ft_in1k \
    vit_large_patch16_224.augreg_in21k_ft_in1k vit_large_patch14_clip_quickgelu_224.openai vit_large_patch14_dinov2.lvd142m \
    --eval-sets eval_sets/pets_3669.json eval_sets/coco_1000.json eval_sets/pets_200.json --out-dir results/final_pretrained
```

**4. Sink vs memory** (knockout, mean swap and linear probe on the artifact tokens of the head-only runs):
```bash
python evaluation.py --mode sinkmem --runs runs/final/*_pets_baseline_L0_s0 --out-dir results/final_sinkmem
```

**5. Figures** (block profiles, norm histograms, attention strips, model survey; untouched models only):
```bash
python evaluation.py --mode measure --pretrained vit_small_patch16_224.augreg_in21k_ft_in1k vit_base_patch16_224.augreg_in21k_ft_in1k \
    deit3_small_patch16_224.fb_in1k vit_small_patch14_dinov2.lvd142m vit_large_patch14_dinov2.lvd142m vit_large_patch14_reg4_dinov2.lvd142m \
    --eval-sets eval_sets/pets_200.json --out-dir results/survey
python -m analysis.figures --results-dir results/survey/artifacts --out-dir results/survey/figures --outlier-rings
```

**6. 8-bit and poster tables** (after steps 2 and 3):
```bash
python -m analysis.quant --runs runs/final/*_pets_*   # 8-bit, 3 calibration draws per run: results/final_quant/quant.csv (about 7 h on one GPU)
python -m analysis.maps                                # results/final/tables.json and tables.txt (CPU, a few minutes)
```
IoU uses a threshold on each map relative to its maximum, chosen on half of the test images and scored on the other half.

## References

Methods this project builds on or compares against:
- T. Ye et al. *Differential Transformer.* ICLR 2025. [arXiv:2410.05258](https://arxiv.org/abs/2410.05258)
- T. Darcet et al. *Vision Transformers Need Registers.* ICLR 2024. [arXiv:2309.16588](https://arxiv.org/abs/2309.16588)
- Y. Bondarenko et al. *Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothing.* NeurIPS 2023. [arXiv:2306.12929](https://arxiv.org/abs/2306.12929)
- E. Miller. *Attention Is Off By One.* 2023. [Blog post](https://www.evanmiller.org/attention-is-off-by-one.html)
- C. Kong et al. *Understanding Differential Transformer Unchains Pretrained Self-Attentions.* NeurIPS 2025. [arXiv:2505.16333](https://arxiv.org/abs/2505.16333)
- E. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- H. Hammoud and B. Ghanem. *DiffCLIP: Differential Attention Meets CLIP.* TMLR 2025. [arXiv:2503.06626](https://arxiv.org/abs/2503.06626)

Pretrained models:
- A. Steiner et al. *How to Train Your ViT? Data, Augmentation, and Regularization in Vision Transformers.* TMLR 2022 (AugReg). [arXiv:2106.10270](https://arxiv.org/abs/2106.10270)
- A. Radford et al. *Learning Transferable Visual Models From Natural Language Supervision.* ICML 2021 (CLIP). [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR 2024. [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)
- H. Touvron, M. Cord and H. Jégou. *DeiT III: Revenge of the ViT.* ECCV 2022. [arXiv:2204.07118](https://arxiv.org/abs/2204.07118)
- R. Wightman. *PyTorch Image Models (timm).* [GitHub](https://github.com/huggingface/pytorch-image-models)

Datasets:
- O. Parkhi et al. *Cats and Dogs.* CVPR 2012 (Oxford-IIIT Pets).
- A. Krizhevsky. *Learning Multiple Layers of Features from Tiny Images.* 2009 (CIFAR-100).
- T.-Y. Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV 2014. [arXiv:1405.0312](https://arxiv.org/abs/1405.0312)
- J. Howard. *Imagenette.* 2019. [GitHub](https://github.com/fastai/imagenette)
- Y. Le and X. Yang. *Tiny ImageNet Visual Recognition Challenge.* CS231N, 2015.
