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

import numpy as np
from PIL import Image

import datetime
import time
from natsort import index_natsorted
from torch.utils.data import DataLoader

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


def attack_main(model_name=None):
    device = th.device("cuda")
    args = create_attack_argparser().parse_args()

    # 根据T自动设置固定参数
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
    
    # 保存 PNG 对抗样本
    adv_img_dir = os.path.join(save_dir, "adversarial_images")
    os.makedirs(adv_img_dir, exist_ok=True)

    logger.configure(dir=save_dir)
    logger.log(args)
    logger.log("creating model and diffusion...")
    temp_dict = model_and_diffusion_defaults()
    temp_dict.update({"attack_method": args.attack_method})
    temp_dict.update({"image_size": args.image_size})


    args_dict = vars(args)
    # args_dict.update(temp_dict)
    for key, value in temp_dict.items():
        if not key in args_dict:
            args_dict[key] = value
    args = argparse.Namespace(**args_dict)

    # creating non-parametric diffusion process
    attack_diffusion = create_diffusion(
        **args_to_dict(args, temp_dict.keys())
    )

    model_name = args.model_name

    attacked_model = attacked_models.model_selection(model_name).eval()

    def AMG_grad_func(x, t, y, eps, attack_type=None):
        assert attack_type is not None
        timestep_map = attack_diffusion.timestep_map
        rescale_timesteps = attack_diffusion.rescale_timesteps
        original_num_steps = attack_diffusion.original_num_steps
        map_tensor = th.tensor(timestep_map, device=t.device, dtype=t.dtype)
        new_ts = map_tensor[t]
        if rescale_timesteps:
            new_ts = new_ts.float() * (1000.0 / original_num_steps)

        with th.enable_grad():
            xt = x.detach().clone().requires_grad_(True)

            pred_xstart = attack_diffusion._predict_xstart_from_eps(xt, t, eps)
            pred_xstart = (pred_xstart / 2 + 0.5).clamp(0, 1)

            def compute_cls_loss(input_for_cls):
                input_for_cls = normalize_for_classifier(input_for_cls)
                logits = attacked_model(input_for_cls)

                if attack_type == "target":
                    log_probs = F.log_softmax(logits, dim=-1)
                    log_probs_selected = log_probs[range(len(logits)), y.view(-1)]
                    return log_probs_selected.sum()
                elif attack_type == "untarget":
                    probs = F.softmax(logits, dim=-1)
                    probs_selected = probs[range(len(logits)), y.view(-1)]
                    zero_nums = (probs_selected == 1).float() * 1e-6
                    log_one_minus_probs_selected = th.log(1 - probs_selected + zero_nums)
                    return log_one_minus_probs_selected.sum()
                else:
                    assert False

            # Original white-box guidance gradient (keep the original branch intact)
            loss_wb = compute_cls_loss(pred_xstart)

            if args.enable_transfer:
                aug_num = args.transfer_aug_num
                grad_transfer_accum = th.zeros_like(xt)

                for aug_idx in range(aug_num):
                    pred_for_cls = transfer_input_diversity(
                        pred_xstart,
                        diversity_prob=args.transfer_diversity_prob,
                        resize_rate=args.transfer_resize_rate,
                        random_flip=args.transfer_random_flip,
                    )
                    loss_transfer = compute_cls_loss(pred_for_cls)
                    grad_transfer_accum = grad_transfer_accum + th.autograd.grad(
                        loss_transfer,
                        xt,
                        retain_graph=True,
                    )[0]

                grad_wb = th.autograd.grad(loss_wb, xt, retain_graph=False)[0]
                grad_transfer = grad_transfer_accum / float(aug_num)
                grad = (1.0 - args.transfer_lambda) * grad_wb + args.transfer_lambda * grad_transfer
            else:
                grad = th.autograd.grad(loss_wb, xt, retain_graph=False)[0]

        return grad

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
        x0_ori = inputs_all.to(device)
        classes_ori = label_ori_all.to(device)
        classes_tar = label_tar_all.to(device)

        """
        attack start
        """
        model_kwargs = {}

        model_kwargs["y_ori"] = classes_ori
        model_kwargs["y_tar"] = classes_tar

        x0_ori = 2.0 * x0_ori - 1.0  # [-1, 1]

        eps_ori = th.randn((batchsize, 3, args.image_size, args.image_size), device=device)
        iter_num = attack_diffusion.num_timesteps

        T = th.tensor([iter_num - 1], dtype=th.int64, device=device)
        x_T_ori = (_extract_into_tensor(attack_diffusion.sqrt_alphas_cumprod, T, x0_ori.shape) * x0_ori
                   + _extract_into_tensor(attack_diffusion.sqrt_one_minus_alphas_cumprod, T,
                                          x0_ori.shape) * eps_ori)

        '''Start AdvAD'''
        results = attack_diffusion.adversarial_attacks_in_diffusing(
            (args.batch_size, 3, args.image_size, args.image_size),
            budget_Xi=args.budget_Xi,
            x0_ori=x0_ori,
            xt_ori_list=None,
            eps_ori_list=[eps_ori],
            noise=x_T_ori,
            model_kwargs=model_kwargs,
            attack_type=args.attack_type,
            AMG_grad_func=AMG_grad_func,
            device=device,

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
        
        # ==========================================================
        # 1. 保留原来的 NPZ 数据
        # ==========================================================
        adv_image = (sample_output * 255).clamp(0, 255)
        all_adv_images.append(adv_image)

        # ==========================================================
        # 2. 同时保存 PNG 对抗样本
        # ==========================================================
        adv_uint8 = (
            sample_output.detach()
            .cpu()
            .mul(255.0)
            .round()
            .clamp(0, 255)
            .to(th.uint8)
        )

        current_bs = adv_uint8.shape[0]
        start_idx = batch_i * batchsize

        for j in range(current_bs):

            # CHW -> HWC
            img_np = adv_uint8[j].permute(1, 2, 0).numpy()

            # 获取对应的原始 ImageId
            image_id = str(image_id_list[start_idx + j])

            # 防止 ImageId 本身带 .png/.jpg 后缀
            image_id = os.path.splitext(image_id)[0]

            save_path = os.path.join(
                adv_img_dir,
                image_id + ".png"
            )

            Image.fromarray(img_np).save(save_path)
        
        # adv_image = (sample_output * 255).clamp(0, 255)
        # all_adv_images.append(adv_image)

        # if (batch_i + 1) * args.batch_size >= 20:
        #     break

    end_time = time.time()
    logger.log("Run time: {}".format(end_time - start_time))

    # all_adv_images = np.stack(all_adv_images, axis=0)
    all_adv_images = th.cat(all_adv_images, dim=0).detach().cpu().numpy()
    all_adv_images = all_adv_images.astype(np.float32) / 255.0

    out_path = os.path.join(save_dir, "adversarial_examples.npz")
    logger.log("Saving to {}".format(out_path))
    np.savez(out_path, all_adv_images)
    th.cuda.empty_cache()

    img_num = len(all_adv_images)
    logger.log("****************** Evaluation start ******************")
    '''Eval normal quanted (8-bit image) results for AdvAD (quant=True)'''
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
        # args.lookahead_beta = 0.20
        # args.lookahead_k = 5
        # args.lookahead_alpha = 0.50
        # 0.15 3 0.2
        
        args.lookahead_beta = 0.15
        args.lookahead_k = 2
        args.lookahead_alpha = 0.90

        args.enable_transfer = True
        args.transfer_aug_num = 4
        args.transfer_diversity_prob = 0.20
        args.transfer_resize_rate = 0.80
        args.transfer_random_flip = False
        args.transfer_lambda = 0.30

    elif T == 100:
        # args.enable_lookahead = True
        # args.lookahead_beta = 0.42
        # args.lookahead_k = 10
        # args.lookahead_alpha = 0.50

        # args.enable_transfer = True
        # args.transfer_aug_num = 1
        # args.transfer_diversity_prob = 0.20
        # args.transfer_resize_rate = 0.92
        # args.transfer_random_flip = False
        # args.transfer_lambda = 0.08
       
        # ok 
        args.enable_lookahead = True
        args.lookahead_beta = 0.35
        args.lookahead_k = 10
        args.lookahead_alpha = 0.50

        args.enable_transfer = True
        args.transfer_aug_num = 1
        args.transfer_diversity_prob = 0.20
        args.transfer_resize_rate = 0.90
        args.transfer_random_flip = False
        args.transfer_lambda = 0.10
        
        # args.enable_lookahead = True
        # args.lookahead_beta = 0.35
        # args.lookahead_k = 3
        # args.lookahead_alpha = 0.10

        # args.enable_transfer = True
        # args.transfer_aug_num = 1
        # args.transfer_diversity_prob = 0.20
        # args.transfer_resize_rate = 0.90
        # args.transfer_random_flip = False
        # args.transfer_lambda = 0.10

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
        timestep_respacing="ddim10",  # control step T with 'ddimT'
        noise_schedule="linear",
        classifier_scale=1,
        use_ddim=True,
        manual_seed=123,
        eta=0,

        batch_size=50,
        budget_Xi=8,  # 0-255
        attack_method="Diff-TMCA",
        attack_type="untarget",
        image_size=224,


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



