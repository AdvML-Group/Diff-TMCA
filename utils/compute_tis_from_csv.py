#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根据已有 CSV 计算 TIS，并更新表中的 TIS 相关列。

TIS 使用之前定义的方法：

    TIS = 0.5 * ASR + 0.1 * L1_score + 0.1 * L2_score
          + 0.1 * SSIM_score + 0.1 * FID_score + 0.1 * LPIPS_score

等价于：

    FIS = 0.2 * (L1_score + L2_score + SSIM_score + FID_score + LPIPS_score)
    TIS = 0.5 * ASR + 0.5 * FIS

其中：
- ASR 使用黑盒平均迁移 ASR，默认读取 CSV 的 Avg 列。
- L1 / L2 按整张图像范数处理。
- L1、L2、FID、LPIPS 越小越好，归一化后转成越大越好。
- SSIM、ASR 越大越好。

重复运行时：
- 如果 CSV 中已经存在 TIS / FIS / 子分数列，会直接覆盖更新；
- 如果不存在，会新增这些列。
"""

import argparse
import math
import os
from typing import Iterable, Optional

import numpy as np
import pandas as pd


DEFAULT_MODEL_COLUMNS = [
    "resnet50", "resnet18", "resnet34", "resnet101", "resnet152",
    "vgg19", "vgg11", "vgg13", "vgg16",
    "densenet121", "densenet161", "densenet169", "densenet201",
    "mobile_v2", "mobile_v3_small", "mobile_v3_large",
    "wrn50", "wrn101",
    "resnext50", "resnext101",
    "efficientnet_b0", "efficientnet_b1", "efficientnet_b2",
    "efficientnet_b3", "efficientnet_b4",
    "inception_v3", "inception_v4", "inception_resnet_v2",
    "googlenet",
    "convnext", "convnext_tiny", "convnext_small", "convnext_large",
    "vit_b_16", "vit_l_16",
    "deit_tiny", "deit_small", "deit_base",
    "pit_b", "cait_s24", "visformer", "levit",
    "convit_tiny", "convit_small", "convit_base",
    "swin", "vim-small",
]


def to_numeric_series(df: pd.DataFrame, col: str, required: bool = True) -> pd.Series:
    """安全读取数值列。"""
    if col not in df.columns:
        if required:
            raise KeyError(f"CSV 中缺少必要列: {col}")
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce")


def clamp01(x: pd.Series) -> pd.Series:
    """限制到 [0, 1]。"""
    return x.clip(lower=0.0, upper=1.0)


def normalize_asr(asr_raw: pd.Series) -> pd.Series:
    """
    ASR 归一化：
    - 如果数值大于 1，认为是百分数，例如 28.36 表示 28.36%，转成 0.2836；
    - 如果数值本身在 0~1，直接使用。
    """
    asr = pd.to_numeric(asr_raw, errors="coerce")
    asr = asr.where(asr <= 1.0, asr / 100.0)
    return clamp01(asr)


def compute_blackbox_avg_asr(
    df: pd.DataFrame,
    model_columns: Iterable[str] = DEFAULT_MODEL_COLUMNS,
    source_model_col: str = "model_name",
) -> pd.Series:
    """
    当 CSV 没有可用 Avg 列时，自动从模型 ASR 列计算黑盒平均 ASR。
    会排除当前行 model_name 对应的白盒模型列。
    注意：这里假设模型列中的 ASR 是百分数。
    """
    existing_model_cols = [c for c in model_columns if c in df.columns]
    if not existing_model_cols:
        raise KeyError("无法计算 ASR：没有 Avg 列，也没有找到模型 ASR 列。")

    model_values = df[existing_model_cols].apply(pd.to_numeric, errors="coerce")
    avg_values = []

    for idx, row in df.iterrows():
        source_model = str(row.get(source_model_col, "")).strip()
        cols = existing_model_cols.copy()

        # 排除白盒源模型，例如 model_name = mobile_v2，则不把 mobile_v2 计入迁移 ASR
        if source_model in cols:
            cols.remove(source_model)

        vals = pd.to_numeric(row[cols], errors="coerce")
        avg_values.append(vals.mean(skipna=True))

    return normalize_asr(pd.Series(avg_values, index=df.index, dtype="float64"))


def get_asr_score(df: pd.DataFrame, asr_col: str) -> pd.Series:
    """
    读取 ASR 分数。
    默认优先用 Avg 列；如果 Avg 不存在或全为空，则自动从模型列计算黑盒平均。
    """
    if asr_col in df.columns:
        asr_score = normalize_asr(to_numeric_series(df, asr_col, required=False))
        if not asr_score.isna().all():
            return asr_score

    # 兼容可能的列名
    for fallback_col in ["blackbox_asr", "transfer_asr", "untarget_asr"]:
        if fallback_col in df.columns:
            asr_score = normalize_asr(to_numeric_series(df, fallback_col, required=False))
            if not asr_score.isna().all():
                return asr_score

    return compute_blackbox_avg_asr(df)


def compute_tis_columns(
    df: pd.DataFrame,
    asr_col: str = "Avg",
    channels: int = 3,
    default_image_size: int = 224,
    default_budget_xi: float = 8.0,
) -> pd.DataFrame:
    """
    计算并更新 TIS 相关列。
    """

    out = df.copy()

    # ===== 读取基础指标 =====
    asr_score = get_asr_score(out, asr_col=asr_col)

    l1_01 = to_numeric_series(out, "avg_l1_0_1")
    l2_01 = to_numeric_series(out, "avg_l2_0_1")
    ssim = to_numeric_series(out, "avg_ssim")
    fid = to_numeric_series(out, "fid")
    lpips = to_numeric_series(out, "avg_lpips")

    # ===== 逐行读取 image_size 和 budget_Xi =====
    if "image_size" in out.columns:
        image_size = to_numeric_series(out, "image_size", required=False).fillna(default_image_size)
    else:
        image_size = pd.Series(default_image_size, index=out.index, dtype="float64")

    if "budget_Xi" in out.columns:
        budget_xi = to_numeric_series(out, "budget_Xi", required=False).fillna(default_budget_xi)
    else:
        budget_xi = pd.Series(default_budget_xi, index=out.index, dtype="float64")

    # 图像范围是 [0,1]，所以 epsilon = budget_Xi / 255
    eps = budget_xi / 255.0
    chw = channels * image_size * image_size

    # 防止异常分母
    eps = eps.replace(0, np.nan)
    chw = chw.replace(0, np.nan)

    # ===== 不可察觉指标归一化，全部变成越大越好 =====
    l1_score = 1.0 - (l1_01 / (chw * eps)).clip(lower=0.0, upper=1.0)
    l2_score = 1.0 - (l2_01 / (eps * np.sqrt(chw))).clip(lower=0.0, upper=1.0)
    ssim_score = clamp01(ssim)

    # FID 无固定上界，用单调递减压缩函数
    fid_nonnegative = fid.clip(lower=0.0)
    fid_score = 1.0 / (1.0 + np.log1p(fid_nonnegative))

    # LPIPS 越小越好，通常在 0~1 附近
    lpips_score = 1.0 - lpips.clip(lower=0.0, upper=1.0)

    fis = (
        0.2 * l1_score
        + 0.2 * l2_score
        + 0.2 * ssim_score
        + 0.2 * fid_score
        + 0.2 * lpips_score
    )

    tis = (
        0.5 * asr_score
        + 0.1 * l1_score
        + 0.1 * l2_score
        + 0.1 * ssim_score
        + 0.1 * fid_score
        + 0.1 * lpips_score
    )

    # ===== 写回/更新列：重复运行会覆盖这些列，而不是新建重复列 =====
    out["tis_asr_score"] = asr_score
    out["tis_l1_score"] = l1_score
    out["tis_l2_score"] = l2_score
    out["tis_ssim_score"] = ssim_score
    out["tis_fid_score"] = fid_score
    out["tis_lpips_score"] = lpips_score
    out["FIS"] = fis
    out["TIS"] = tis

    return out


def main():
    parser = argparse.ArgumentParser(description="Read CSV and compute/update TIS columns.")
    parser.add_argument("--input_csv", type=str, required=True, help="输入 CSV 路径")
    parser.add_argument("--output_csv", type=str, default=None, help="输出 CSV 路径；不指定且非 inplace 时自动加 _with_tis")
    parser.add_argument("--inplace", action="store_true", help="直接覆盖原 CSV")
    parser.add_argument("--asr_col", type=str, default="Avg", help="ASR 列名，默认 Avg")
    parser.add_argument("--channels", type=int, default=3, help="图像通道数，默认 3")
    parser.add_argument("--default_image_size", type=int, default=224, help="缺少 image_size 列时使用的默认尺寸")
    parser.add_argument("--default_budget_xi", type=float, default=8.0, help="缺少 budget_Xi 列时使用的默认扰动预算")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    out = compute_tis_columns(
        df,
        asr_col=args.asr_col,
        channels=args.channels,
        default_image_size=args.default_image_size,
        default_budget_xi=args.default_budget_xi,
    )

    if args.inplace:
        output_csv = args.input_csv
    elif args.output_csv is not None:
        output_csv = args.output_csv
    else:
        root, ext = os.path.splitext(args.input_csv)
        output_csv = root + "_with_tis" + ext

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    out.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"Saved CSV with updated TIS columns to: {output_csv}")

    show_cols = [
        c for c in [
            "attack_id",
            "model_name",
            args.asr_col,
            "tis_asr_score",
            "tis_l1_score",
            "tis_l2_score",
            "tis_ssim_score",
            "tis_fid_score",
            "tis_lpips_score",
            "FIS",
            "TIS",
        ] if c in out.columns
    ]

    print(out[show_cols].to_string(index=False))


if __name__ == "__main__":
    # =========================
    # 直接在这里写 CSV 路径
    # =========================
    input_csv = "./attack_results/eval.csv"

    # 输出路径
    output_csv = "./attack_results/eval_with_tis.csv"

    # 是否直接覆盖原文件
    inplace = False

    # 读取 CSV
    df = pd.read_csv(input_csv)

    # 计算 / 更新 TIS
    out = compute_tis_columns(
        df,
        asr_col="Avg",
        channels=3,
        default_image_size=224,
        default_budget_xi=8.0,
    )

    # 如果 inplace=True，就直接覆盖原来的 input_csv
    save_path = input_csv if inplace else output_csv

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    out.to_csv(save_path, index=False, encoding="utf-8-sig")

    print(f"Saved CSV with updated TIS columns to: {save_path}")

    show_cols = [
        c for c in [
            "attack_id",
            "Avg",
            "whitebox_model",
            "whitebox_asr",
            "transfer_asr_avg",
            "transfer_asr_count",
            "tis_asr_score",
            "tis_l1_score",
            "tis_l2_score",
            "tis_ssim_score",
            "tis_fid_score",
            "tis_lpips_score",
            "FIS",
            "TIS",
        ] if c in out.columns
    ]

    print(out[show_cols].to_string(index=False))
