import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np
import os
from art.estimators.classification import PyTorchClassifier
import timm
from timm import create_model

import warnings
import pytorch_fid.fid_score as fid_score

warnings.filterwarnings("ignore")


def get_vim_model(type="small"):
    import sys

    sys.path.append('../Vim/vim')
    import models_mamba

    if type == "small":
        model_name = 'vim_small_patch16_224_bimambav2_final_pool_mean_abs_pos_embed_with_midclstok_div2'
        path = "../Vim/ckpts/vim_s_midclstok_80p5acc.pth"
    elif type == "tiny":
        model_name = 'vim_tiny_patch16_224_bimambav2_final_pool_mean_abs_pos_embed_with_midclstok_div2'
        path = "../Vim/ckpts/vim_t_midclstok_76p1acc.pth"
    else:
        raise ValueError(f"Unsupported Vim type: {type}")

    print("Creating Vim")
    model = create_model(
        model_name=model_name,
        pretrained=False,
        num_classes=1000,
        drop_rate=0.0,
        drop_path_rate=0.1,
        drop_block_rate=None,
        img_size=224,
    )
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    model.cuda()
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params:', n_parameters)
    return model


def get_vmamba_model():

    import sys

    sys.path.append("../VMamba/classification")

    from models.vmamba import VSSM


    print("Creating VMamba-S")


    model = VSSM(
        depths=[2, 2, 15, 2],
        dims=96,
        num_classes=1000,

        drop_path_rate=0.3,

        # SSM
        ssm_d_state=1,
        ssm_ratio=2.0,
        ssm_dt_rank="auto",
        ssm_conv=3,
        ssm_conv_bias=False,

        forward_type="v05_noz",

        # MLP
        mlp_ratio=4.0,

        # downsample / patch
        downsample_version="v3",
        patchembed_version="v2",

        norm_layer="ln2d",
    )


    ckpt_path = "../VMamba/checkpoints/vssm_small_0229_ckpt_epoch_222.pth"


    checkpoint = torch.load(
        ckpt_path,
        map_location="cpu"
    )


    if "model" in checkpoint:
        checkpoint = checkpoint["model"]


    # 去除可能的前缀
    new_state_dict = {}

    for k, v in checkpoint.items():

        if k.startswith("module."):
            k = k[7:]

        new_state_dict[k] = v


    msg = model.load_state_dict(
        new_state_dict,
        strict=False
    )


    print(msg)

    print("Loaded VMamba-S")


    return model.cuda()

# -----------------------------
# 兼容 torchvision 新旧版本的加载方式
# -----------------------------
# def _load_torchvision_model(builder, weight_enum_name=None, **kwargs):
#     """
#     优先兼容旧版 torchvision 的 pretrained=True 写法；
#     若失败，再尝试新版 weights=xxx 的写法。
#     """
#     try:
#         return builder(pretrained=True, **kwargs)
#     except TypeError:
#         if weight_enum_name is None:
#             return builder(**kwargs)
#         weights = getattr(models, weight_enum_name).IMAGENET1K_V1
#         return builder(weights=weights, **kwargs)

def _load_torchvision_model(builder, weight_enum_name, **kwargs):
    kwargs = dict(kwargs)

    # 记录是否想在加载后关闭 aux logits
    disable_aux_after_load = False

    # inception_v3 / googlenet 在加载官方预训练权重时，不能直接传 aux_logits=False
    if builder in [models.inception_v3, models.googlenet]:
        if kwargs.get("aux_logits", None) is False:
            kwargs.pop("aux_logits")
            disable_aux_after_load = True

    try:
        model = builder(pretrained=True, **kwargs)
    except TypeError:
        weight_enum = getattr(models, weight_enum_name)
        model = builder(weights=weight_enum.IMAGENET1K_V1, **kwargs)

    # 加载完权重后再关闭辅助分支
    if disable_aux_after_load:
        model.aux_logits = False
        if builder == models.inception_v3:
            model.AuxLogits = None
        elif builder == models.googlenet:
            model.aux1 = None
            model.aux2 = None

    return model

# -----------------------------
# timm 模型加载
# -----------------------------
def _load_timm_model(model_name):
    return timm.create_model(model_name, pretrained=True)


# -----------------------------
# 主选择函数
# -----------------------------
def model_selection(name):
    name = name.lower()

    # ===== ResNet 系列 =====
    if name == "resnet18":
        model = _load_torchvision_model(models.resnet18, "ResNet18_Weights")
    elif name == "resnet34":
        model = _load_torchvision_model(models.resnet34, "ResNet34_Weights")
    elif name == "resnet50":
        model = _load_torchvision_model(models.resnet50, "ResNet50_Weights")
    elif name == "resnet101":
        model = _load_torchvision_model(models.resnet101, "ResNet101_Weights")
    elif name == "resnet152":
        model = _load_torchvision_model(models.resnet152, "ResNet152_Weights")

    # ===== VGG 系列 =====
    elif name == "vgg11":
        model = _load_torchvision_model(models.vgg11, "VGG11_Weights")
    elif name == "vgg13":
        model = _load_torchvision_model(models.vgg13, "VGG13_Weights")
    elif name == "vgg16":
        model = _load_torchvision_model(models.vgg16, "VGG16_Weights")
    elif name == "vgg19":
        model = _load_torchvision_model(models.vgg19, "VGG19_Weights")
    elif name == "vgg11_bn":
        model = _load_torchvision_model(models.vgg11_bn, "VGG11_BN_Weights")
    elif name == "vgg13_bn":
        model = _load_torchvision_model(models.vgg13_bn, "VGG13_BN_Weights")
    elif name == "vgg16_bn":
        model = _load_torchvision_model(models.vgg16_bn, "VGG16_BN_Weights")
    elif name == "vgg19_bn":
        model = _load_torchvision_model(models.vgg19_bn, "VGG19_BN_Weights")

    # ===== DenseNet 系列 =====
    elif name == "densenet121":
        model = _load_torchvision_model(models.densenet121, "DenseNet121_Weights")
    elif name == "densenet161":
        model = _load_torchvision_model(models.densenet161, "DenseNet161_Weights")
    elif name == "densenet169":
        model = _load_torchvision_model(models.densenet169, "DenseNet169_Weights")
    elif name == "densenet201":
        model = _load_torchvision_model(models.densenet201, "DenseNet201_Weights")

    # ===== MobileNet 系列 =====
    elif name == "mobile_v2" or name == "mobilenet_v2":
        model = _load_torchvision_model(models.mobilenet_v2, "MobileNet_V2_Weights")
    elif name == "mobile_v3_small" or name == "mobilenet_v3_small":
        model = _load_torchvision_model(models.mobilenet_v3_small, "MobileNet_V3_Small_Weights")
    elif name == "mobile_v3_large" or name == "mobilenet_v3_large":
        model = _load_torchvision_model(models.mobilenet_v3_large, "MobileNet_V3_Large_Weights")

    # ===== Wide-ResNet / ResNeXt =====
    elif name == "wrn50" or name == "wide_resnet50_2":
        model = _load_torchvision_model(models.wide_resnet50_2, "Wide_ResNet50_2_Weights")
    elif name == "wrn101" or name == "wide_resnet101_2":
        model = _load_torchvision_model(models.wide_resnet101_2, "Wide_ResNet101_2_Weights")
    elif name == "resnext50" or name == "resnext50_32x4d":
        model = _load_torchvision_model(models.resnext50_32x4d, "ResNeXt50_32X4D_Weights")
    elif name == "resnext101" or name == "resnext101_32x8d":
        model = _load_torchvision_model(models.resnext101_32x8d, "ResNeXt101_32X8D_Weights")

    # ===== EfficientNet =====
    elif name == "efficientnet_b0":
        model = _load_torchvision_model(models.efficientnet_b0, "EfficientNet_B0_Weights")
    elif name == "efficientnet_b1":
        model = _load_torchvision_model(models.efficientnet_b1, "EfficientNet_B1_Weights")
    elif name == "efficientnet_b2":
        model = _load_torchvision_model(models.efficientnet_b2, "EfficientNet_B2_Weights")
    elif name == "efficientnet_b3":
        model = _load_torchvision_model(models.efficientnet_b3, "EfficientNet_B3_Weights")
    elif name == "efficientnet_b4":
        model = _load_torchvision_model(models.efficientnet_b4, "EfficientNet_B4_Weights")
    elif name == "efficientnet_v2_s":
        model = _load_torchvision_model(models.efficientnet_v2_s, "EfficientNet_V2_S_Weights")
    elif name == "efficientnet_v2_m":
        model = _load_torchvision_model(models.efficientnet_v2_m, "EfficientNet_V2_M_Weights")

    # ===== Inception / GoogleNet =====
    elif name == "googlenet":
        model = _load_torchvision_model(models.googlenet, "GoogLeNet_Weights", aux_logits=False)
    elif name == "inception_v3":
        model = _load_torchvision_model(models.inception_v3, "Inception_V3_Weights", aux_logits=False)
    elif name == "inception_v4":
        model = _load_timm_model("inception_v4")
    elif name == "inception_resnet_v2":
        model = _load_timm_model("inception_resnet_v2")

    # ===== ConvNeXt =====
    elif name == "convnext" or name == "convnext_base":
        model = _load_torchvision_model(models.convnext_base, "ConvNeXt_Base_Weights")
    elif name == "convnext_tiny":
        model = _load_torchvision_model(models.convnext_tiny, "ConvNeXt_Tiny_Weights")
    elif name == "convnext_small":
        model = _load_torchvision_model(models.convnext_small, "ConvNeXt_Small_Weights")
    elif name == "convnext_large":
        model = _load_torchvision_model(models.convnext_large, "ConvNeXt_Large_Weights")

    # ===== RegNet =====
    elif name == "regnet_y_8gf":
        model = _load_torchvision_model(models.regnet_y_8gf, "RegNet_Y_8GF_Weights")
    elif name == "regnet_y_16gf":
        model = _load_torchvision_model(models.regnet_y_16gf, "RegNet_Y_16GF_Weights")
    elif name == "regnet_x_8gf":
        model = _load_torchvision_model(models.regnet_x_8gf, "RegNet_X_8GF_Weights")
    elif name == "regnet_x_16gf":
        model = _load_torchvision_model(models.regnet_x_16gf, "RegNet_X_16GF_Weights")

        # ===== torchvision ViT =====
    elif name == "vit_b_16":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
    elif name == "vit_l_16":
        model = models.vit_l_16(weights=models.ViT_L_16_Weights.DEFAULT)
    elif name in ["vit_t", "vit_t_16", "vit_tiny"]:
        model = timm.create_model("vit_tiny_patch16_224", pretrained=True)
    elif name in ["vit_s", "vit_s_16", "vit_small"]:
        model = timm.create_model("vit_small_patch16_224", pretrained=True)

        # ===== timm Transformer family =====
    elif name == "deit_tiny":
        model = timm.create_model("deit_tiny_patch16_224.fb_in1k", pretrained=True)
    elif name == "deit_small":
        model = timm.create_model("deit_small_patch16_224.fb_in1k", pretrained=True)
    elif name == "deit_base":
        model = timm.create_model("deit_base_patch16_224.fb_in1k", pretrained=True)

    elif name == "pit_b":
        model = timm.create_model("pit_b_224.in1k", pretrained=True)
    elif name in ["pit_t", "pit_tiny"]:
        model = timm.create_model("pit_ti_224.in1k", pretrained=True)
    elif name in ["pit_s", "pit_small"]:
        model = timm.create_model("pit_s_224.in1k", pretrained=True)

    elif name == "cait_s24":
        model = timm.create_model("cait_s24_224.fb_dist_in1k", pretrained=True)

    elif name == "visformer":
        model = timm.create_model("visformer_small.in1k", pretrained=True)

    elif name == "levit":
        model = timm.create_model("levit_256.fb_dist_in1k", pretrained=True)

        # ===== ConViT =====
    elif name == "convit_tiny":
        model = timm.create_model("convit_tiny.fb_in1k", pretrained=True)
    elif name == "convit_small":
        model = timm.create_model("convit_small.fb_in1k", pretrained=True)
    elif name == "convit_base":
        model = timm.create_model("convit_base.fb_in1k", pretrained=True)

    # ===== 你原来已有的非 CNN / 其他模型 =====
    elif name == "swin":
        model = models.swin_b(weights=models.Swin_B_Weights.IMAGENET1K_V1)
    elif name == "vim-small":
        model = get_vim_model("small")
    elif name == "vim-tiny":
        model = get_vim_model("tiny")
    elif name == "vmamba_s":
        model = get_vmamba_model()

    else:
        raise NotImplementedError(
            f"No such model: {name}. "
            f"Please check the spelling or add a new branch in model_selection()."
        )

    return model.cuda()


if __name__ == "__main__":
    test_model_name = "vmamba_s"  # 你可以改成任意上面支持的名字测试
    model = model_selection(test_model_name)
    print(f"Loaded model: {test_model_name}")
    print(model)
