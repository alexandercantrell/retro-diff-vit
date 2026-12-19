AUGREG_S = "vit_small_patch16_224.augreg_in21k_ft_in1k"
AUGREG_B = "vit_base_patch16_224.augreg_in21k_ft_in1k"
DEIT3_S = "deit3_small_patch16_224.fb_in1k"
DINOV2_S = "vit_small_patch14_dinov2.lvd142m"
DINOV2_L = "vit_large_patch14_dinov2.lvd142m"
DINOV2_L_REG = "vit_large_patch14_reg4_dinov2.lvd142m"

LABELS = {
    AUGREG_S: "AugReg-S",
    AUGREG_B: "AugReg-B",
    DEIT3_S: "DeiT-III-S",
    DINOV2_S: "DINOv2-S",
    DINOV2_L: "DINOv2-L",
    DINOV2_L_REG: "DINOv2-L-Reg4",
}

STRIP_MODELS = [AUGREG_S, DINOV2_L, DINOV2_L_REG]
HIST_PANELS = [[AUGREG_S], [DINOV2_L, DINOV2_L_REG]]

SURVEY_MODELS = {
    AUGREG_S: "AugReg",
    AUGREG_B: "AugReg",
    DEIT3_S: "DeiT-III",
    DINOV2_S: "DINOv2",
    DINOV2_L: "DINOv2",
    DINOV2_L_REG: "DINOv2 + reg4"
}

FAMILY_ORDER = ["AugReg", "DeiT-III", "DINOv2", "DINOv2 + reg4"]

MARKERS = {"AugReg": "o", "DeiT-III": "s", "DINOv2": "^", "DINOv2 + reg4": "v"}
