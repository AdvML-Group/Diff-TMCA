"""
Some code about the implementation of basic diffusion process is based on the open-source code of the paper
"Diffusion Models Beat GANs on Image Synthesis"
https://github.com/openai/guided-diffusion
"""

import argparse
import csv
import os
import random

import numpy as np

import torch as th
import torch.nn.functional as F

import datetime
import time
from natsort import index_natsorted
from torch.utils.data import DataLoader
from torchcam.methods import GradCAM as TorchCAMGradCAM
from pytorch_grad_cam import GradCAM as PyTorchGradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from ImageNet_Compatible_Dataset import ImageNet_Compatible
from eval_all import eval_all
from utils import logger
import attacked_models
from utils.log_parser import export_attack_to_results_csv
from utils.script_util import (
    model_and_diffusion_defaults,
    add_dict_to_argparser,
    args_to_dict, create_diffusion
)


##load image metadata (Image_ID, true label, and target label)
def load_ground_truth(csv_filename):
    image_id_list = []
    label_ori_list = []
    label_tar_list = []

    with open(csv_filename) as csvfile:
        reader = csv.DictReader(csvfile, delimiter=',')
        for row in reader:
            image_id_list.append(row['ImageId'])
            label_ori_list.append(int(row['TrueLabel']) - 1)
            label_tar_list.append(int(row['TargetClass']) - 1)

    sorted_indices = index_natsorted(image_id_list)
    image_id_list = [image_id_list[i] for i in sorted_indices]
    label_ori_list = [label_ori_list[i] for i in sorted_indices]
    label_tar_list = [label_tar_list[i] for i in sorted_indices]

    return image_id_list, label_ori_list, label_tar_list


def _extract_into_tensor(arr, timesteps, broadcast_shape):
    res = th.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)


def normalize_for_classifier(x):
    """
    x: [0, 1] range, NCHW
    """
    mean = th.as_tensor([0.485, 0.456, 0.406], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    std = th.as_tensor([0.229, 0.224, 0.225], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def transfer_input_diversity(x, diversity_prob=0.7, resize_rate=0.9, random_flip=False):
    """
    DI-style differentiable data augmentation for transferability.
    Keep output resolution unchanged so attacked_model can be used directly.

    Args:
        x: [0, 1] range, NCHW
        diversity_prob: probability of applying random resize+pad
        resize_rate: minimum resize ratio, should be in (0, 1]
        random_flip: whether to enable random horizontal flip
    """
    assert x.dim() == 4, "x should be NCHW"
    assert 0 < resize_rate <= 1.0, "resize_rate should be in (0, 1]"

    out = x
    img_h, img_w = x.shape[-2], x.shape[-1]

    if random_flip and th.rand(1, device=x.device).item() < 0.5:
        out = th.flip(out, dims=[3])

    if th.rand(1, device=x.device).item() > diversity_prob:
        return out

    low_h = max(1, int(img_h * resize_rate))
    low_w = max(1, int(img_w * resize_rate))
    rnd_h = int(th.randint(low_h, img_h + 1, (1,), device=x.device).item())
    rnd_w = int(th.randint(low_w, img_w + 1, (1,), device=x.device).item())

    resized = F.interpolate(out, size=(rnd_h, rnd_w), mode="bilinear", align_corners=False)

    pad_h = img_h - rnd_h
    pad_w = img_w - rnd_w
    pad_top = int(th.randint(0, pad_h + 1, (1,), device=x.device).item())
    pad_bottom = pad_h - pad_top
    pad_left = int(th.randint(0, pad_w + 1, (1,), device=x.device).item())
    pad_right = pad_w - pad_left

    padded = F.pad(resized, [pad_left, pad_right, pad_top, pad_bottom], value=0.0)
    return padded

def direction_conflict_rectification(g_wb, g_tr, eps=1e-12):
    """
    Directional Conflict Rectification (DCR).
    Decompose the transfer-enhanced gradient into the component parallel to
    the white-box gradient and its residual component, and remove only the
    projection component that is opposite to the white-box gradient.

    Args:
        g_wb: white-box guidance gradient, NCHW.
        g_tr: transfer-enhanced / augmented-view gradient, NCHW.
        eps: numerical stability term.

    Returns:
        Rectified transfer-enhanced gradient with conflicting projection removed.
    """
    inner = (g_tr * g_wb).flatten(1).sum(dim=1).view(-1, 1, 1, 1)
    wb_norm_sq = (g_wb * g_wb).flatten(1).sum(dim=1).view(-1, 1, 1, 1)

    proj_coeff = inner / (wb_norm_sq + eps)
    conflict_coeff = th.minimum(proj_coeff, th.zeros_like(proj_coeff))

    g_tr_rectified = g_tr - conflict_coeff * g_wb
    return g_tr_rectified

def _parse_name_list(names):
    """
    Parse comma-separated model names.
    Example: "resnet50,mobile_v3_large,densenet121"
    """
    if isinstance(names, (list, tuple)):
        return [str(x).strip() for x in names if str(x).strip()]
    return [x.strip() for x in str(names).split(',') if x.strip()]


def _parse_weight_list(weights, num_models):
    """
    Parse comma-separated ensemble weights and normalize them to sum to 1.
    If weights are empty or length mismatch, use uniform weights.
    """
    if weights is None or str(weights).strip() == "":
        parsed = [1.0 / num_models] * num_models
    else:
        try:
            parsed = [float(x.strip()) for x in str(weights).split(',') if x.strip()]
        except Exception:
            parsed = [1.0 / num_models] * num_models

        if len(parsed) != num_models:
            print(
                f"[Warning] surrogate_weights length {len(parsed)} != "
                f"surrogate_names length {num_models}. Use uniform weights."
            )
            parsed = [1.0 / num_models] * num_models

    weight_sum = float(sum(parsed))
    if weight_sum <= 0:
        parsed = [1.0 / num_models] * num_models
    else:
        parsed = [w / weight_sum for w in parsed]
    return parsed


def _freeze_model(model):
    """Freeze model parameters but keep gradient flow w.r.t. input."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _normalize_grad(grad, mode="mean_abs", eps=1e-12):
    """
    Normalize each sample's gradient to reduce scale dominance among models.

    mode:
        - "none": no normalization
        - "mean_abs": grad / mean(abs(grad))
        - "l2": grad / ||grad||_2
        - "linf": grad / max(abs(grad))
    """
    mode = str(mode).lower()
    if mode == "none":
        return grad

    if mode == "mean_abs":
        denom = grad.abs().mean(dim=(1, 2, 3), keepdim=True)
    elif mode == "l2":
        denom = grad.view(grad.shape[0], -1).norm(p=2, dim=1).view(-1, 1, 1, 1)
    elif mode == "linf":
        denom = grad.abs().view(grad.shape[0], -1).max(dim=1)[0].view(-1, 1, 1, 1)
    else:
        raise ValueError(f"Unknown ensemble_grad_norm mode: {mode}")

    return grad / (denom + eps)


def _grad_scale(grad, mode="mean_abs", eps=1e-12):
    """
    Compute per-sample gradient scale. Used to preserve original average scale
    after model-wise normalization.
    """
    mode = str(mode).lower()
    if mode == "none":
        return th.ones((grad.shape[0], 1, 1, 1), dtype=grad.dtype, device=grad.device)
    if mode == "mean_abs":
        return grad.abs().mean(dim=(1, 2, 3), keepdim=True).detach() + eps
    if mode == "l2":
        return grad.view(grad.shape[0], -1).norm(p=2, dim=1).view(-1, 1, 1, 1).detach() + eps
    if mode == "linf":
        return grad.abs().view(grad.shape[0], -1).max(dim=1)[0].view(-1, 1, 1, 1).detach() + eps
    raise ValueError(f"Unknown ensemble_grad_norm mode: {mode}")


# =========================================================
# SLIC-based Multi-Granularity Perturbation Mask
# =========================================================
def _normalize_np_map(x, eps=1e-8):
    """
    Normalize a numpy map to [0, 1].
    """
    x = x.astype(np.float32)
    x_min = float(x.min())
    x_max = float(x.max())
    return (x - x_min) / (x_max - x_min + eps)


def _get_slic_config(mode):
    """
    Convert a simple mode name to fixed SLIC settings.

    Args:
        mode:
            - "single": one middle-granularity SLIC partition.
            - "multi": fine/middle/coarse SLIC partitions.

    Returns:
        segments, weights
    """
    mode = str(mode).lower().strip()

    if mode == "single":
        # ImageNet-Compatible uses 224x224 inputs. 300 segments give a stable
        # middle-fine partition: not too coarse and not overly fragmented.
        return (300,), (1.0,)

    if mode == "multi":
        # Fine / middle / coarse granularity for 224x224 ImageNet-Compatible.
        # Compared with (500,150,30), this avoids an overly coarse 30-segment
        # branch and gives a smoother fine-to-coarse hierarchy.
        return (600, 300, 150), (0.33, 0.34, 0.33)

    raise ValueError(f"Unknown slic_mode: {mode}. Please use 'single' or 'multi'.")


def _find_last_conv_layer_name(model):
    """Return the last Conv2d layer name for CNN Grad-CAM fallback."""
    last_name = None
    for name, module in model.named_modules():
        if isinstance(module, th.nn.Conv2d):
            last_name = name
    if last_name is None:
        raise ValueError(
            "No Conv2d layer was found for Grad-CAM. "
            "Please specify a target layer for this model."
        )
    return last_name


def _build_cam_extractor(model, model_name):
    """Build a temporary Grad-CAM extractor and return (extractor, backend)."""
    name = str(model_name).lower()

    if "swin" in name:
        def reshape_transform(tensor):
            if tensor.dim() != 4:
                raise ValueError(f"Unexpected Swin activation shape: {tuple(tensor.shape)}")
            return tensor.permute(0, 3, 1, 2)

        if not hasattr(model, "features"):
            raise ValueError(
                "The current Swin model has no 'features' attribute. "
                "Please set the correct target layer in _build_cam_extractor()."
            )
        extractor = PyTorchGradCAM(
            model=model,
            target_layers=[model.features],
            reshape_transform=reshape_transform,
        )
        return extractor, "pytorch_grad_cam"

    known_target_layers = {
        "resnet50": "layer4",
        "wrn50": "layer4",
        "salmanr50": "layer4",
        "inception_v3": "Mixed_7c",
        "vgg19": "features.36",
        "mobile_v2": "features.17",
        "convnext": "features",
        "densenet121": "features.denseblock4",
        "mobile_v3_large": "features.16",
    }
    target_layer = known_target_layers.get(name, _find_last_conv_layer_name(model))
    extractor = TorchCAMGradCAM(model, target_layer=target_layer)
    return extractor, "torchcam"


def _release_cam_extractor(extractor, backend):
    """Remove temporary Grad-CAM hooks after mask generation."""
    if backend == "torchcam" and hasattr(extractor, "remove_hooks"):
        extractor.remove_hooks()
    elif backend == "pytorch_grad_cam" and hasattr(extractor, "activations_and_grads"):
        extractor.activations_and_grads.release()


def _normalize_cam(cam):
    """Normalize one CAM to [0, 1]."""
    cam = np.asarray(cam, dtype=np.float32)
    cam = np.maximum(cam, 0.0)
    return _normalize_np_map(cam)


def _resize_cam(cam, image_size):
    """Resize a 2-D CAM to image_size x image_size."""
    cam_tensor = th.from_numpy(cam).float().view(1, 1, cam.shape[0], cam.shape[1])
    cam_tensor = F.interpolate(
        cam_tensor,
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    return cam_tensor[0, 0].cpu().numpy()


def generate_batch_semantic_cam(
    attacked_model,
    clean_images,
    labels,
    model_name,
    image_size,
):
    """
    Generate one original-class Grad-CAM map for each clean image.

    The model may have frozen parameters. Therefore the classifier input is
    explicitly marked as requiring gradients so Grad-CAM can backpropagate to
    the hooked activations without changing model parameters.
    """
    extractor, backend = _build_cam_extractor(attacked_model, model_name)
    cams = []

    try:
        for sample_idx in range(clean_images.shape[0]):
            input_tensor = normalize_for_classifier(
                clean_images[sample_idx:sample_idx + 1]
            ).detach().requires_grad_(True)
            class_idx = int(labels[sample_idx].item())

            attacked_model.zero_grad(set_to_none=True)
            with th.enable_grad():
                if backend == "torchcam":
                    scores = attacked_model(input_tensor)
                    cam_output = extractor(class_idx, scores)[0]
                    if cam_output.dim() == 3:
                        cam_output = cam_output[0]
                    cam = cam_output.detach().float().cpu().numpy()
                else:
                    targets = [ClassifierOutputTarget(class_idx)]
                    cam = extractor(input_tensor=input_tensor, targets=targets)[0]

            cam = _resize_cam(_normalize_cam(cam), image_size)
            cams.append(_normalize_cam(cam))
    finally:
        _release_cam_extractor(extractor, backend)
        attacked_model.zero_grad(set_to_none=True)

    return np.stack(cams, axis=0).astype(np.float32)


def _region_mean_scores(labels, score_map):
    """Average a pixel score map inside every SLIC superpixel."""
    labels = labels.astype(np.int64)
    lab_flat = labels.reshape(-1)
    score_flat = score_map.reshape(-1).astype(np.float32)
    counts = np.bincount(lab_flat).astype(np.float32)
    sums = np.bincount(lab_flat, weights=score_flat).astype(np.float32)
    return sums / (counts + 1e-8), counts


def _selected_values(values, selected, hard_mask):
    """
    Match the soft/hard scaling rule used by the pixel and block masks.

    hard_mask=True:
        selected positions are 1 and unselected positions are 0.

    hard_mask=False:
        selected positions retain their original per-pixel values and
        unselected positions are set to 0.
    """
    if hard_mask:
        return selected.astype(np.float32)
    return np.where(selected, values, 0.0).astype(np.float32)


def _select_regions_by_area(labels, region_scores, keep_ratio):
    """
    Select complete SLIC regions in descending score order until their
    cumulative area reaches keep_ratio of the image.
    """
    _, counts = _region_mean_scores(labels, np.ones_like(labels, dtype=np.float32))
    order = np.argsort(-region_scores)
    target_pixels = int(np.ceil(float(keep_ratio) * labels.size))

    selected = np.zeros_like(region_scores, dtype=bool)
    covered = 0
    for region_id in order:
        selected[region_id] = True
        covered += int(counts[region_id])
        if covered >= target_pixels:
            break

    return selected


def build_slic_multigrain_mask(
    x,
    semantic_maps,
    mode="single",
    percentile=40.0,
    hard_mask=False,
):
    """
    Build a Lab-SLIC perturbation mask scored by Grad-CAM.

    Main idea:
        1) Convert the RGB image to Lab inside SLIC and construct irregular regions.
           Grad-CAM does not participate in the SLIC partition.

        2) Score every complete SLIC superpixel by its mean Grad-CAM response.

        3) Convert the regional scores to a pixel-aligned score map and use a
           percentile threshold, exactly like pixel/block percentile masks:

               threshold = Percentile(region_score_map, percentile)

           For example, percentile=40 keeps approximately the highest 60% area.
           Because every pixel in the same superpixel has the same regional
           score, a complete irregular SLIC region is retained or removed.

        4) hard_mask=True returns a 0/1 mask. hard_mask=False follows the
           same scaling rule as the pixel/block masks: selected SLIC regions
           retain their original per-pixel Grad-CAM values, while unselected
           regions are set to zero. The regional mean score is used only to
           decide whether the whole irregular superpixel is selected.

    Args:
        x: Tensor [B, 3, H, W], clean images in [0, 1].
        semantic_maps: numpy array [B, H, W], original-class Grad-CAM maps.
        mode: "single" or "multi".
        percentile: regional-score percentile in [0, 100]. A value t keeps
                    approximately the highest (100-t)% image area.
        hard_mask: True gives a 0/1 mask; False gives a soft regional mask.

    Returns:
        Tensor [B, 1, H, W], mask values in [0, 1].
    """
    try:
        from skimage.segmentation import slic
    except ImportError as exc:
        raise ImportError(
            "SLIC mask requires scikit-image. Please run: "
            "pip install scikit-image"
        ) from exc

    assert x.dim() == 4 and x.shape[1] == 3, "x should be [B, 3, H, W]"
    assert 0.0 <= float(percentile) <= 100.0, "percentile should be in [0, 100]"

    segments, weights = _get_slic_config(mode)
    compactness = 10.0
    sigma = 1.0

    device = x.device
    dtype = x.dtype
    B, C, H, W = x.shape

    semantic_maps = np.asarray(semantic_maps, dtype=np.float32)
    if semantic_maps.shape != (B, H, W):
        raise ValueError(
            f"semantic_maps shape should be {(B, H, W)}, got {semantic_maps.shape}"
        )

    x_np = x.detach().clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()
    masks = []

    for b in range(B):
        img = x_np[b].astype(np.float32)
        semantic_map = _normalize_cam(semantic_maps[b])

        # SLIC uses the clean RGB image and internally converts it to Lab.
        # Grad-CAM is used later only to score the generated regions.
        slic_input = img

        region_score_maps = []
        labels_per_scale = []

        for n_seg in segments:
            try:
                labels = slic(
                    slic_input,
                    n_segments=int(n_seg),
                    compactness=compactness,
                    sigma=sigma,
                    start_label=0,
                    channel_axis=-1,
                    convert2lab=True,
                )
            except TypeError:
                # Compatibility with older scikit-image versions.
                labels = slic(
                    slic_input,
                    n_segments=int(n_seg),
                    compactness=compactness,
                    sigma=sigma,
                    start_label=0,
                    multichannel=True,
                    convert2lab=True,
                )

            labels = labels.astype(np.int64)

            # CAM does not affect SLIC boundaries. It only evaluates the
            # semantic importance of each complete irregular region.
            region_scores, _ = _region_mean_scores(labels, semantic_map)
            region_scores = _normalize_np_map(region_scores)
            region_score_map = region_scores[labels].astype(np.float32)

            labels_per_scale.append(labels)
            region_score_maps.append(region_score_map)

        # Single mode uses one map. Multi mode fuses fine/middle/coarse scores.
        fused_score_map = np.zeros((H, W), dtype=np.float32)
        for w, region_score_map in zip(weights, region_score_maps):
            fused_score_map += float(w) * region_score_map
        fused_score_map = _normalize_np_map(fused_score_map)

        # Use the main/middle SLIC partition as the final irregular spatial unit.
        anchor_idx = int(np.argmax(np.asarray(weights, dtype=np.float32)))
        anchor_labels = labels_per_scale[anchor_idx]
        anchor_scores, _ = _region_mean_scores(anchor_labels, fused_score_map)
        anchor_scores = _normalize_np_map(anchor_scores)
        anchor_score_map = anchor_scores[anchor_labels].astype(np.float32)

        # Percentile t has the same direction as the pixel/block masks:
        # t=40 keeps approximately the highest 60% area; t=90 keeps ~10%.
        threshold = float(np.percentile(anchor_score_map, float(percentile)))
        selected_map = anchor_score_map >= threshold

        # The complete SLIC region is selected by its regional score.
        # hard_mask=False keeps the original per-pixel CAM value inside the
        # selected region, while hard_mask=True produces a binary 0/1 mask.
        mask = _selected_values(
            values=semantic_map,
            selected=selected_map,
            hard_mask=hard_mask,
        )

        masks.append(mask[None, :, :])

    mask_np = np.stack(masks, axis=0).astype(np.float32)
    return th.from_numpy(mask_np).to(device=device, dtype=dtype)

def attack_main(model_name=None):
    device = th.device("cuda")
    # Hard-coded mode: only use values from create_attack_argparser().defaults.
    # Command-line arguments are intentionally ignored.
    args = create_attack_argparser().parse_args()

    # 根据 T 自动设置固定参数；这里仍然保留你原来的 DI / Lookahead 参数逻辑
    args = apply_fixed_params_by_T(args)

    if model_name is not None:
        args.model_name = model_name
    else:
        model_name = args.model_name

    if (args.model_name == "swin" or args.model_name == "convnext") and args.batch_size > 50:
        args.batch_size = 50

    if args.manual_seed is not None:
        print(args.manual_seed)
        random.seed(args.manual_seed)
        np.random.seed(args.manual_seed)
        th.manual_seed(args.manual_seed)
        th.cuda.manual_seed(args.manual_seed)
        th.cuda.manual_seed_all(args.manual_seed)
        th.benchmark = False
        th.deterministic = True

    save_dir = 'attack_results/'
    today = datetime.date.today()
    now = time.strftime("_%H%M%S")
    file_name = "attack" + (str(today).replace('-', '') + now)
    save_dir = os.path.join(save_dir, file_name)
    os.makedirs(save_dir, exist_ok=True)

    logger.configure(dir=save_dir)
    logger.log(args)
    logger.log("creating model and diffusion...")
    temp_dict = model_and_diffusion_defaults()
    temp_dict.update({"attack_method": args.attack_method})
    temp_dict.update({"image_size": args.image_size})

    args_dict = vars(args)
    for key, value in temp_dict.items():
        if key not in args_dict:
            args_dict[key] = value
    args = argparse.Namespace(**args_dict)

    # creating non-parametric diffusion process
    attack_diffusion = create_diffusion(
        **args_to_dict(args, temp_dict.keys())
    )

    model_name = args.model_name
    args.ensemble_grad_norm = str(args.ensemble_grad_norm).lower()

    # =========================================================
    # Multi-model surrogate setting
    # =========================================================
    if args.enable_ensemble:
        surrogate_names = _parse_name_list(args.surrogate_names)
    else:
        surrogate_names = [model_name]

    assert len(surrogate_names) > 0, "surrogate_names should not be empty."
    surrogate_weights = _parse_weight_list(args.surrogate_weights, len(surrogate_names))

    logger.log(f"[AMG Ensemble] enable_ensemble={args.enable_ensemble}")
    logger.log(f"[AMG Ensemble] surrogate_names={surrogate_names}")
    logger.log(f"[AMG Ensemble] surrogate_weights={surrogate_weights}")
    logger.log(f"[AMG Ensemble] ensemble_grad_norm={args.ensemble_grad_norm}")
    logger.log(f"[AMG Ensemble] ensemble_preserve_scale={args.ensemble_preserve_scale}")

    surrogate_models = []
    for name in surrogate_names:
        print(f"[AMG Ensemble] Loading surrogate model: {name}")
        model = attacked_models.model_selection(name)
        model = _freeze_model(model).to(device)
        surrogate_models.append(model)

    def AMG_grad_func(x, t, y, eps, attack_type=None):
        """
        DI-enhanced multi-model AMG gradient.

        For each surrogate model m:
            1) compute original AMG gradient g_m^ori on pred_xstart
            2) compute DI gradient g_m^DI with transfer_input_diversity
            3) fuse inside each model:
                   g_m = (1 - lambda) * g_m^ori + lambda * g_m^DI
            4) normalize model-wise gradient to avoid scale dominance
            5) ensemble gradients across models by surrogate_weights

        The returned gradient is still passed to the original AdvAD diffusion step,
        so PC constraint and Lookahead smoothing remain unchanged.
        """
        assert attack_type is not None

        # 保留原来的 timestep 处理逻辑
        timestep_map = attack_diffusion.timestep_map
        rescale_timesteps = attack_diffusion.rescale_timesteps
        original_num_steps = attack_diffusion.original_num_steps
        map_tensor = th.tensor(timestep_map, device=t.device, dtype=t.dtype)
        new_ts = map_tensor[t]
        if rescale_timesteps:
            new_ts = new_ts.float() * (1000.0 / original_num_steps)

        with th.enable_grad():
            xt = x.detach().clone().requires_grad_(True)

            # predicted clean image \hat{x}_0, then map from [-1, 1] to [0, 1]
            pred_xstart = attack_diffusion._predict_xstart_from_eps(xt, t, eps)
            pred_xstart = (pred_xstart / 2 + 0.5).clamp(0, 1)

            def compute_cls_loss(input_for_cls, cls_model):
                """
                Same loss as your original single-model AMG, but now model is an argument.
                """
                input_for_cls = normalize_for_classifier(input_for_cls)
                logits = cls_model(input_for_cls)

                if attack_type == "target":
                    # targeted attack: increase target class log-probability
                    log_probs = F.log_softmax(logits, dim=-1)
                    log_probs_selected = log_probs[range(len(logits)), y.view(-1)]
                    return log_probs_selected.sum()

                elif attack_type == "untarget":
                    # untargeted attack: decrease true-class probability
                    probs = F.softmax(logits, dim=-1)
                    probs_selected = probs[range(len(logits)), y.view(-1)]
                    zero_nums = (probs_selected == 1).float() * 1e-6
                    log_one_minus_probs_selected = th.log(1 - probs_selected + zero_nums)
                    return log_one_minus_probs_selected.sum()

                else:
                    raise ValueError(f"Unknown attack_type: {attack_type}")

            grad_ens = th.zeros_like(xt)
            scale_ens = th.zeros((xt.shape[0], 1, 1, 1), dtype=xt.dtype, device=xt.device)

            for model_idx, (cls_model, weight) in enumerate(zip(surrogate_models, surrogate_weights)):
                # ---------------------------------------------------------
                # 1) 原始 AMG 梯度：g_m^ori
                # ---------------------------------------------------------
                loss_wb = compute_cls_loss(pred_xstart, cls_model)

                if args.enable_transfer:
                    # -----------------------------------------------------
                    # 2) 原来的 DI 数据增强梯度：g_m^DI
                    #    注意：这里是每个 surrogate model 内部都做 DI
                    # -----------------------------------------------------
                    aug_num = int(args.transfer_aug_num)
                    grad_transfer_accum = th.zeros_like(xt)

                    for aug_idx in range(aug_num):
                        pred_for_cls = transfer_input_diversity(
                            pred_xstart,
                            diversity_prob=args.transfer_diversity_prob,
                            resize_rate=args.transfer_resize_rate,
                            random_flip=args.transfer_random_flip,
                        )
                        loss_transfer = compute_cls_loss(pred_for_cls, cls_model)
                        grad_transfer_accum = grad_transfer_accum + th.autograd.grad(
                            loss_transfer,
                            xt,
                            retain_graph=True,
                            create_graph=False,
                        )[0]

                    grad_wb = th.autograd.grad(
                        loss_wb,
                        xt,
                        retain_graph=True,
                        create_graph=False,
                    )[0]
                    grad_transfer = grad_transfer_accum / float(aug_num)
                    # grad_transfer = direction_conflict_rectification(grad_wb, grad_transfer)

                    # -----------------------------------------------------
                    # 3) 模型内部融合：原始 AMG + DI 增强 AMG
                    # -----------------------------------------------------
                    grad_m = (1.0 - args.transfer_lambda) * grad_wb + args.transfer_lambda * grad_transfer

                else:
                    grad_m = th.autograd.grad(
                        loss_wb,
                        xt,
                        retain_graph=True,
                        create_graph=False,
                    )[0]

                # ---------------------------------------------------------
                # 4) 模型间融合前的梯度归一化
                #    preserve_scale=True 时：先统一方向尺度，再恢复平均原始尺度
                # ---------------------------------------------------------
                if args.ensemble_grad_norm != "none":
                    scale_m = _grad_scale(grad_m, mode=args.ensemble_grad_norm)
                    grad_m_for_ens = _normalize_grad(grad_m, mode=args.ensemble_grad_norm)
                    scale_ens = scale_ens + float(weight) * scale_m
                else:
                    grad_m_for_ens = grad_m

                # ---------------------------------------------------------
                # 5) 多模型 AMG 梯度集成
                # ---------------------------------------------------------
                grad_ens = grad_ens + float(weight) * grad_m_for_ens

            if args.ensemble_grad_norm != "none" and args.ensemble_preserve_scale:
                grad_ens = grad_ens * scale_ens

        return grad_ens.detach()

    image_id_list, label_ori_list, label_tar_list = load_ground_truth('dataset/images.csv')
    assert len(image_id_list) == len(label_ori_list) == len(label_tar_list)

    all_adv_images = []

    batchsize = args.batch_size
    image_dataset = ImageNet_Compatible(root="dataset", image_size=args.image_size)

    # from torch.utils.data import Subset
    # image_dataset = Subset(image_dataset, range(50)) # 只取前 50 张

    data_loader = DataLoader(image_dataset, batch_size=batchsize, shuffle=False, drop_last=False)

    start_time = time.time()

    for batch_i, (inputs_all, label_ori_all, label_tar_all) in enumerate(data_loader):
        print("samples: {} / {}".format((batch_i + 1) * batchsize, len(image_dataset)))
        x0_ori = inputs_all.to(device)  # [0, 1]
        classes_ori = label_ori_all.to(device)
        classes_tar = label_tar_all.to(device)
        cur_batch_size = x0_ori.shape[0]

        """
        attack start
        """
        model_kwargs = {}

        model_kwargs["y_ori"] = classes_ori
        model_kwargs["y_tar"] = classes_tar

        # ---------------------------------------------------------
        # Build Lab-SLIC regions and score them with Grad-CAM from clean x_ori.
        # Important: build mask before mapping x0_ori from [0, 1] to [-1, 1].
        # ---------------------------------------------------------
        slic_mask = None
        if args.enable_slic_mask:
            # Use the first surrogate model to generate original-class Grad-CAM.
            # The ensemble attack itself still uses all surrogate models unchanged.
            semantic_cams = generate_batch_semantic_cam(
                attacked_model=surrogate_models[0],
                clean_images=x0_ori,
                labels=classes_ori,
                model_name=surrogate_names[0],
                image_size=args.image_size,
            )

            slic_mask = build_slic_multigrain_mask(
                x=x0_ori,
                semantic_maps=semantic_cams,
                mode=args.slic_mode,
                percentile=args.slic_percentile,
                hard_mask=args.slic_hard,
            )

            # -----------------------------------------------------
            # Relax the SLIC-GradCAM mask toward an all-one mask.
            #
            # strength = 1.0: use the original SLIC-GradCAM mask.
            # strength = 0.0: use an all-one mask, equivalent to no
            #                 spatial amplitude suppression.
            # 0 < strength < 1: preserve semantic weighting while
            #                    allowing more perturbation in low-CAM areas.
            # -----------------------------------------------------
            mask_strength = float(args.slic_mask_strength)
            if not 0.0 <= mask_strength <= 1.0:
                raise ValueError(
                    f"slic_mask_strength should be in [0, 1], got {mask_strength}"
                )

            slic_mask = (
                (1.0 - mask_strength) * th.ones_like(slic_mask)
                + mask_strength * slic_mask
            ).clamp(0.0, 1.0)

            nonzero_ratio = (slic_mask > 0).float().mean().item()
            print(
                f"[Lab-SLIC CAM-Scored Mask] mode={args.slic_mode}, "
                f"percentile={args.slic_percentile}, hard={args.slic_hard}, "
                f"strength={args.slic_mask_strength}, "
                f"shape={tuple(slic_mask.shape)}, "
                f"min={slic_mask.min().item():.4f}, "
                f"max={slic_mask.max().item():.4f}, "
                f"mean={slic_mask.mean().item():.4f}, "
                f"nonzero_ratio={nonzero_ratio:.4f}"
            )

        x0_ori = 2.0 * x0_ori - 1.0  # [-1, 1]

        eps_ori = th.randn((cur_batch_size, 3, args.image_size, args.image_size), device=device)
        iter_num = attack_diffusion.num_timesteps

        T = th.tensor([iter_num - 1], dtype=th.int64, device=device)
        x_T_ori = (_extract_into_tensor(attack_diffusion.sqrt_alphas_cumprod, T, x0_ori.shape) * x0_ori
                   + _extract_into_tensor(attack_diffusion.sqrt_one_minus_alphas_cumprod, T,
                                          x0_ori.shape) * eps_ori)

        """Start AdvAD"""
        results = attack_diffusion.adversarial_attacks_in_diffusing(
            (cur_batch_size, 3, args.image_size, args.image_size),
            budget_Xi=args.budget_Xi,
            x0_ori=x0_ori,
            xt_ori_list=None,
            eps_ori_list=[eps_ori],
            noise=x_T_ori,
            model_kwargs=model_kwargs,
            attack_type=args.attack_type,
            AMG_grad_func=AMG_grad_func,
            device=device,
            classifier_scale=args.classifier_scale,

            # Lab-SLIC mask scored by Grad-CAM.
            # The actual spatial masking is applied after Lookahead smoothing
            # inside AdvAD_Lookahead_DI_SLIC.attack_ddim_sample.
            slic_mask=slic_mask,

            enable_lookahead=args.enable_lookahead,
            lookahead_beta=args.lookahead_beta,
            lookahead_k=args.lookahead_k,
            lookahead_alpha=args.lookahead_alpha,
        )

        """
        attack end
        """
        sample_output = results["proj_sample"]
        sample_output = (sample_output / 2. + 0.5).clamp(0, 1)
        adv_image = (sample_output * 255).clamp(0, 255)
        all_adv_images.append(adv_image)

        # if (batch_i + 1) * args.batch_size >= 20:
        #     break

    end_time = time.time()
    logger.log("Run time: {}".format(end_time - start_time))

    all_adv_images = th.cat(all_adv_images, dim=0).detach().cpu().numpy()
    all_adv_images = all_adv_images.astype(np.float32) / 255.0

    out_path = os.path.join(save_dir, "adversarial_examples.npz")
    logger.log("Saving to {}".format(out_path))
    np.savez(out_path, all_adv_images)
    th.cuda.empty_cache()

    img_num = len(all_adv_images)
    logger.log("****************** Evaluation start ******************")
    """Eval normal quanted (8-bit image) results for AdvAD (quant=True)"""
    eval_all(file_name=file_name, re_logger=False, quant=True, model_name=model_name)
    logger.log("****************** Evaluation complete ******************")

    # 根据log打印csv
    export_attack_to_results_csv(file_name)

def apply_fixed_params_by_T(args):
    """
    Different fixed hyperparameters for different diffusion steps T.
    This is not per-step dynamic scheduling.
    It only assigns one fixed parameter set for each T.
    """

    respacing = str(args.timestep_respacing)

    if respacing.startswith("ddim"):
        T = int(respacing.replace("ddim", ""))
    else:
        T = int(respacing)

    if T == 10:
        args.enable_lookahead = True
        args.lookahead_beta = 0.15
        args.lookahead_k = 2
        args.lookahead_alpha = 0.90

        args.enable_transfer = True
        args.transfer_aug_num = 4
        args.transfer_diversity_prob = 0.20
        args.transfer_resize_rate = 0.80
        args.transfer_random_flip = False
        args.transfer_lambda = 0.30

    elif T == 50:
        args.enable_lookahead = True
        args.lookahead_beta = 0.30
        args.lookahead_k = 10
        args.lookahead_alpha = 0.50

        args.enable_transfer = True
        args.transfer_aug_num = 2
        args.transfer_diversity_prob = 0.20
        args.transfer_resize_rate = 0.85
        args.transfer_random_flip = False
        args.transfer_lambda = 0.20

    elif T == 100:
        args.enable_lookahead = True
        args.lookahead_beta = 0.42
        args.lookahead_k = 10
        args.lookahead_alpha = 0.50

        args.enable_transfer = True
        args.transfer_aug_num = 1
        args.transfer_diversity_prob = 0.20
        args.transfer_resize_rate = 0.92
        args.transfer_random_flip = False
        args.transfer_lambda = 0.08

    elif T == 500:
        args.enable_lookahead = True
        args.lookahead_beta = 0.50
        args.lookahead_k = 10
        args.lookahead_alpha = 0.50

        args.enable_transfer = True
        args.transfer_aug_num = 1
        args.transfer_diversity_prob = 0.20
        args.transfer_resize_rate = 0.93
        args.transfer_random_flip = False
        args.transfer_lambda = 0.06

    elif T == 1000:
        args.enable_lookahead = True
        args.lookahead_beta = 0.50
        args.lookahead_k = 100
        args.lookahead_alpha = 0.50

        args.enable_transfer = True
        args.transfer_aug_num = 1
        args.transfer_diversity_prob = 0.20
        args.transfer_resize_rate = 0.95
        args.transfer_random_flip = False
        args.transfer_lambda = 0.05

    else:
        print(f"[Warning] No fixed params for T={T}. Keep default args.")

    print(
        f"[T-specific Fixed Params] T={T}, "
        f"lookahead_beta={args.lookahead_beta}, "
        f"lookahead_k={args.lookahead_k}, "
        f"lookahead_alpha={args.lookahead_alpha}, "
        f"transfer_aug_num={args.transfer_aug_num}, "
        f"transfer_diversity_prob={args.transfer_diversity_prob}, "
        f"transfer_resize_rate={args.transfer_resize_rate}, "
        f"transfer_lambda={args.transfer_lambda}"
    )

    return args

def create_attack_argparser():
    defaults = dict(
        timestep_respacing="ddim50",  # control step T with 'ddimT'
        noise_schedule="linear",
        classifier_scale=1,
        use_ddim=True,
        manual_seed=123,
        eta=0,

        batch_size=50,
        budget_Xi=8,  # 0-255
        attack_method="Diff-TMCA-EM",
        attack_type="untarget",
        image_size=224,

        # Multi-model AMG ensemble
        enable_ensemble=True,
        surrogate_names="resnet50,mobile_v3_large,densenet121",
        # surrogate_names="mobile_v2,inception_v4,resnet18",
        surrogate_weights="0.33,0.33,0.34",
        ensemble_grad_norm="mean_abs",  # choices: none, mean_abs, l2, linf
        ensemble_preserve_scale=True,

        # Lookahead-style cross-step smoothing
        enable_lookahead=True,
        lookahead_beta=0.2,
        lookahead_k=10,
        lookahead_alpha=0.5,

        # Transferability enhancement via differentiable data augmentation
        enable_transfer=True,
        transfer_aug_num=4,
        transfer_diversity_prob=0.2,
        transfer_resize_rate=0.8,
        transfer_random_flip=False,
        transfer_lambda=0.3,

        # Lab-SLIC partition with Grad-CAM regional scoring
        # Lab color distance determines irregular boundaries; CAM only scores/selects regions.
        enable_slic_mask=True,
        slic_mode="single",                 # recommended first: single; optional: multi
        # 0 keeps all SLIC regions before soft CAM scaling
        # slic_percentile=55.0, # T = 10
        # slic_percentile=60.0, # T = 50
        # slic_percentile=80.0, # T = 100
        slic_percentile=90.0, # T = 500-old
        # slic_percentile=97.0, # T = 500
        # slic_percentile=98.0, # T = 1000
        slic_hard=False,                    # False: selected pixels keep original CAM; True: 0/1
        # 1=current mask; 0=no mask; lower usually improves transferability
        # (1-slic_mask_strength + slic_mask_strength * mask)
        # slic_mask_strength=0.6, # T = 10
        # slic_mask_strength=0.7, # T = 50
        # slic_mask_strength=0.90, # T = 100
        slic_mask_strength=0.90, # T = 500-old
        # slic_mask_strength=0.94, # T = 500
        # slic_mask_strength=0.95, # T = 1000

        model_name="resnet50",
        # model_name="convnext",
        # model_name="swin",
        # model_name="vim-small",
        # model_name="mobile_v2",
    )

    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    attack_main()
