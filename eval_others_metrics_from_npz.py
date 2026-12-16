import argparse
import csv
import datetime
import os
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from natsort import index_natsorted
from tqdm import tqdm

try:
    from utils import logger
except Exception:
    import logger

try:
    from piq import multi_scale_ssim, fsim, DISTS
except Exception as e:
    raise ImportError(
        "Failed to import PIQ. Please install it first: pip install piq"
    ) from e

try:
    from torchvision.models import inception_v3, Inception_V3_Weights
except Exception as e:
    raise ImportError(
        "Failed to import torchvision inception_v3. Please check torchvision installation."
    ) from e


# =========================
# 数据读取
# =========================
def load_ground_truth(csv_filename: str) -> Tuple[List[str], List[int], List[int]]:
    image_id_list = []
    label_ori_list = []
    label_tar_list = []

    with open(csv_filename, newline='') as csvfile:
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


def load_clean_images(images_root: str, csv_path: str, image_num: int, image_size: int) -> np.ndarray:
    image_id_list, _, _ = load_ground_truth(csv_path)
    all_clean_images = []
    for i in tqdm(range(image_num), desc='Loading clean images'):
        original_image = Image.open(os.path.join(images_root, image_id_list[i] + '.png')).convert('RGB')
        original_image = original_image.resize((image_size, image_size), resample=Image.LANCZOS)
        original_image = np.array(original_image).astype(np.float32)
        all_clean_images.append(original_image)
    return np.stack(all_clean_images, axis=0)  # [N, H, W, C], 0~255


# =========================
# KID 所需：Inception 特征提取
# =========================
class Identity(nn.Module):
    def forward(self, x):
        return x


def build_inception_feature_extractor(device: torch.device) -> nn.Module:
    """构造 InceptionV3 特征提取器，输出 2048 维特征。"""
    try:
        weights = Inception_V3_Weights.DEFAULT
        model = inception_v3(
            weights=weights,
            aux_logits=True,
            transform_input=False
        )
    except Exception:
        model = inception_v3(
            pretrained=True,
            aux_logits=True,
            transform_input=False
        )

    model.fc = Identity()

    if hasattr(model, "AuxLogits"):
        model.AuxLogits = None
    if hasattr(model, "aux_logits"):
        model.aux_logits = False

    model.eval()
    model.to(device)
    return model


def preprocess_for_inception(x: torch.Tensor) -> torch.Tensor:
    """输入 x: [B,3,H,W], 取值 0~1；输出满足 InceptionV3 输入要求。"""
    x = F.interpolate(x, size=(299, 299), mode='bilinear', align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    x = (x - mean) / std
    return x


def extract_inception_features(
    model: nn.Module,
    images: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    """images: [N,H,W,C], 0~255 -> 返回 [N,D] 特征。"""
    feats = []
    num = images.shape[0]
    with torch.no_grad():
        for start in tqdm(range(0, num, batch_size), desc='Extracting KID features'):
            end = min(start + batch_size, num)
            batch = torch.from_numpy(images[start:end]).permute(0, 3, 1, 2).float().to(device) / 255.0
            batch = preprocess_for_inception(batch)
            out = model(batch)
            if isinstance(out, tuple):
                out = out[0]
            if hasattr(out, 'logits'):
                out = out.logits
            feats.append(out.detach().cpu())
    return torch.cat(feats, dim=0)


# =========================
# KID 计算
# =========================
def polynomial_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """KID 使用的三阶多项式核。"""
    dim = x.shape[1]
    return ((x @ y.t()) / dim + 1.0) ** 3


def kid_subset_mmd2_unbiased(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """无偏 MMD^2 估计。x,y: [m,d]"""
    m = x.shape[0]
    if m < 2:
        raise ValueError('KID subset size must be >= 2')

    k_xx = polynomial_kernel(x, x)
    k_yy = polynomial_kernel(y, y)
    k_xy = polynomial_kernel(x, y)

    sum_xx = (k_xx.sum() - torch.diagonal(k_xx).sum()) / (m * (m - 1))
    sum_yy = (k_yy.sum() - torch.diagonal(k_yy).sum()) / (m * (m - 1))
    mean_xy = k_xy.mean()

    return sum_xx + sum_yy - 2.0 * mean_xy


def compute_kid(
    feats_x: torch.Tensor,
    feats_y: torch.Tensor,
    subset_size: int = 100,
    num_subsets: int = 100,
    seed: int = 123,
) -> Tuple[float, float]:
    """
    返回 KID 的均值和标准差。
    值越小越好。
    """
    n = min(feats_x.shape[0], feats_y.shape[0])
    if n < 2:
        raise ValueError('At least 2 samples are required to compute KID.')

    subset_size = min(subset_size, n)
    if subset_size < 2:
        raise ValueError('Effective KID subset size must be >= 2.')

    g = torch.Generator(device='cpu')
    g.manual_seed(seed)

    scores = []
    for _ in range(num_subsets):
        idx_x = torch.randperm(feats_x.shape[0], generator=g)[:subset_size]
        idx_y = torch.randperm(feats_y.shape[0], generator=g)[:subset_size]
        x_sub = feats_x[idx_x].float()
        y_sub = feats_y[idx_y].float()
        mmd2 = kid_subset_mmd2_unbiased(x_sub, y_sub)
        scores.append(mmd2.item())

    scores = np.asarray(scores, dtype=np.float64)
    return float(scores.mean()), float(scores.std(ddof=1) if len(scores) > 1 else 0.0)


# =========================
# CSV 汇总
# =========================
SUMMARY_FIELDNAMES = [
    'examples',
    'Avg L1   (0-255)',
    'Avg L1   (0-1)',
    'Avg MS-SSIM',
    'Avg DISTS',
    'Avg FSIM',
    'KID Mean',
    'KID Std',
]


def upsert_summary_csv(summary_csv_path: str, row_dict: dict) -> None:
    """
    将当前评估结果写入 attack_results/other_metrics.csv
    - 若 examples 不存在：追加新行
    - 若 examples 已存在：更新该行
    """
    os.makedirs(os.path.dirname(summary_csv_path), exist_ok=True)

    rows = []
    found = False

    if os.path.exists(summary_csv_path):
        with open(summary_csv_path, 'r', newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            existing_fields = reader.fieldnames or []
            for row in reader:
                normalized = {k: row.get(k, '') for k in SUMMARY_FIELDNAMES}
                if row.get('examples', '') == row_dict['examples']:
                    normalized.update(row_dict)
                    found = True
                rows.append(normalized)

    if not found:
        rows.append({k: row_dict.get(k, '') for k in SUMMARY_FIELDNAMES})

    with open(summary_csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


# =========================
# 主评估函数
# =========================
def eval_others_metrics_from_npz(
    file_name: str,
    re_logger: bool = True,
    quant: bool = False,
    images_root: str = './dataset/images/',
    csv_path: str = './dataset/images.csv',
    batch_size: int = 8,
    kid_batch_size: int = 32,
    kid_subset_size: int = 100,
    kid_num_subsets: int = 100,
    seed: int = 123,
    device: str = 'cuda',
    summary_csv_path: str = './attack_results/other_metrics.csv',
):
    file_dir = os.path.join('attack_results', file_name)
    if re_logger:
        today = datetime.date.today()
        now = time.strftime('_%H%M%S')
        save_dir = file_dir + '/eval_selected_' + (str(today).replace('-', '') + now)
        os.makedirs(save_dir, exist_ok=True)
        logger.configure(dir=save_dir)

    logger.log('******* Evaluating {} selected quality metrics ({}) *******'.format(
        file_name, '8-bit Quanted' if quant else 'Un-quanted'
    ))

    npz_file = os.path.join(file_dir, 'adversarial_examples.npz')
    if not os.path.exists(npz_file):
        raise FileNotFoundError(f'Cannot find npz file: {npz_file}')

    npz_data = np.load(npz_file)
    if 'arr_0' not in npz_data:
        raise KeyError("Expected key 'arr_0' in adversarial_examples.npz")

    all_adv_images = npz_data['arr_0']  # [N,C,H,W], 0~1
    all_adv_images = all_adv_images.transpose(0, 2, 3, 1) * 255.0
    all_adv_images = np.clip(all_adv_images, 0, 255).astype(np.float32)

    if quant:
        all_adv_images = np.round(all_adv_images)

    image_num = all_adv_images.shape[0]
    image_size = all_adv_images.shape[2]
    all_clean_images = load_clean_images(images_root, csv_path, image_num, image_size)

    valid_mask = np.any(np.abs(all_adv_images - all_clean_images) > 0, axis=(1, 2, 3))
    failed_num = int((~valid_mask).sum())
    valid_adv_images = all_adv_images[valid_mask]
    valid_clean_images = all_clean_images[valid_mask]

    valid_num = valid_adv_images.shape[0]
    if valid_num == 0:
        logger.log('Failed Img Num: {}'.format(failed_num))
        logger.log('No valid adversarial images remain after removing identical samples.')
        logger.log('******* Done *******')
        return

    logger.log('Total Img Num: {}'.format(image_num))
    logger.log('Failed Img Num: {}'.format(failed_num))
    logger.log('Valid Img Num: {}'.format(valid_num))

    device = torch.device(device if torch.cuda.is_available() and 'cuda' in device else 'cpu')
    logger.log('Using device: {}'.format(device))

    dists_metric = DISTS(reduction='none').to(device).eval()

    all_l1_255 = 0.0
    all_l1_01 = 0.0
    all_msssim = 0.0
    all_dists_score = 0.0
    all_fsim = 0.0

    with torch.no_grad():
        for start in tqdm(range(0, valid_num, batch_size), desc='Computing image-level metrics'):
            end = min(start + batch_size, valid_num)
            adv = torch.from_numpy(valid_adv_images[start:end]).permute(0, 3, 1, 2).float().to(device) / 255.0
            clean = torch.from_numpy(valid_clean_images[start:end]).permute(0, 3, 1, 2).float().to(device) / 255.0

            perturb_01 = adv - clean
            perturb_255 = perturb_01 * 255.0

            l1_255 = perturb_255.abs().flatten(1).sum(dim=1)
            l1_01 = perturb_01.abs().flatten(1).sum(dim=1)
            all_l1_255 += l1_255.sum().item()
            all_l1_01 += l1_01.sum().item()

            ms_ssim_score = multi_scale_ssim(adv, clean, data_range=1.0, reduction='none')
            ms_ssim_score = ms_ssim_score.reshape(-1)
            all_msssim += ms_ssim_score.sum().item()

            # PIQ 的 DISTS 返回距离/损失，数值越小越好
            dists_value = dists_metric(adv, clean)
            dists_value = dists_value.reshape(-1)
            all_dists_score += dists_value.sum().item()

            fsim_score = fsim(adv, clean, data_range=1.0, reduction='none', chromatic=True)
            fsim_score = fsim_score.reshape(-1)
            all_fsim += fsim_score.sum().item()

    inception = build_inception_feature_extractor(device)
    adv_feats = extract_inception_features(inception, valid_adv_images, device, kid_batch_size)
    clean_feats = extract_inception_features(inception, valid_clean_images, device, kid_batch_size)
    kid_mean, kid_std = compute_kid(
        adv_feats,
        clean_feats,
        subset_size=kid_subset_size,
        num_subsets=kid_num_subsets,
        seed=seed,
    )

    avg_l1_255 = all_l1_255 / valid_num
    avg_l1_01 = all_l1_01 / valid_num
    avg_msssim = all_msssim / valid_num
    avg_dists = all_dists_score / valid_num
    avg_fsim = all_fsim / valid_num

    logger.log('Avg L1   (0-255): {:.4f}'.format(avg_l1_255))
    logger.log('Avg L1   (0-1): {:.6f}'.format(avg_l1_01))
    logger.log('Avg MS-SSIM: {:.6f}'.format(avg_msssim))
    logger.log('Avg DISTS: {:.6f}'.format(avg_dists))
    logger.log('Avg FSIM: {:.6f}'.format(avg_fsim))
    logger.log('KID Mean: {:.8f}'.format(kid_mean))
    logger.log('KID Std : {:.8f}'.format(kid_std))

    csv_row = {
        'examples': file_name,
        'Avg L1   (0-255)': f'{avg_l1_255:.4f}',
        'Avg L1   (0-1)': f'{avg_l1_01:.6f}',
        'Avg MS-SSIM': f'{avg_msssim:.6f}',
        'Avg DISTS': f'{avg_dists:.6f}',
        'Avg FSIM': f'{avg_fsim:.6f}',
        'KID Mean': f'{kid_mean:.8f}',
        'KID Std': f'{kid_std:.8f}',
    }
    upsert_summary_csv(summary_csv_path=summary_csv_path, row_dict=csv_row)
    logger.log('Summary CSV saved to: {}'.format(summary_csv_path))
    logger.log('******* Done *******')


# =========================
# 命令行入口
# =========================
def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate L1, MS-SSIM, DISTS, FSIM and KID from NPZ adversarial samples.')
    parser.add_argument('--file_name', type=str, required=True,
                        help='Result directory name under attack_results/, e.g. attack_resnet50')
    parser.add_argument('--quant', action='store_true',
                        help='Whether to quantize adversarial images to 8-bit before evaluation')
    parser.add_argument('--images_root', type=str, default='./dataset/images/',
                        help='Root directory of clean PNG images')
    parser.add_argument('--csv_path', type=str, default='./dataset/images.csv',
                        help='CSV path containing ImageId / TrueLabel / TargetClass')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for L1 / MS-SSIM / DISTS / FSIM')
    parser.add_argument('--kid_batch_size', type=int, default=32,
                        help='Batch size for Inception feature extraction used by KID')
    parser.add_argument('--kid_subset_size', type=int, default=100,
                        help='Subset size used by KID')
    parser.add_argument('--kid_num_subsets', type=int, default=100,
                        help='Number of subsets used by KID')
    parser.add_argument('--seed', type=int, default=123,
                        help='Random seed for KID subset sampling')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device string, e.g. cuda / cuda:0 / cpu')
    parser.add_argument('--summary_csv_path', type=str, default='./attack_results/other_metrics.csv',
                        help='Path to summary csv. Default: ./attack_results/other_metrics.csv')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    eval_others_metrics_from_npz(
        file_name=args.file_name,
        re_logger=True,
        quant=args.quant,
        images_root=args.images_root,
        csv_path=args.csv_path,
        batch_size=args.batch_size,
        kid_batch_size=args.kid_batch_size,
        kid_subset_size=args.kid_subset_size,
        kid_num_subsets=args.kid_num_subsets,
        seed=args.seed,
        device=args.device,
        summary_csv_path=args.summary_csv_path,
    )
