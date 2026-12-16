#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从已有 CSV 中读取 L1/L2/SSIM/FID/LPIPS 等指标，并计算 FIS。

FIS 定义：
    FIS = 0.2*L1_score + 0.2*L2_score + 0.2*SSIM_score + 0.2*FID_score + 0.2*LPIPS_score

其中：
    L1_score    = 1 - min(L1 / (C*H*W*eps), 1)
    L2_score    = 1 - min(L2 / (eps*sqrt(C*H*W)), 1)
    SSIM_score  = clip(SSIM, 0, 1)
    FID_score   = 1 / (1 + log(1 + FID))
    LPIPS_score = 1 - min(max(LPIPS, 0), 1)

说明：
- 默认读取列名：avg_l1_0_1, avg_l2_0_1, avg_ssim, fid, avg_lpips。
- 如果 CSV 中已有 FIS 或 FIS 子分数列，会直接覆盖更新，不会重复新增。
- eps 默认从每行的 budget_Xi 读取，并按 eps = budget_Xi / 255 转换到 0~1 尺度。
- image_size 默认从每行的 image_size 读取；如果没有，则使用命令行参数 --image-size。
"""

import argparse
import csv
import math
import os
from typing import Dict, List, Optional


# ===== 默认输入列名：与你当前 CSV 保持一致 =====
DEFAULT_COL_L1 = "avg_l1_0_1"
DEFAULT_COL_L2 = "avg_l2_0_1"
DEFAULT_COL_SSIM = "avg_ssim"
DEFAULT_COL_FID = "fid"
DEFAULT_COL_LPIPS = "avg_lpips"
DEFAULT_COL_BUDGET = "budget_Xi"
DEFAULT_COL_IMAGE_SIZE = "image_size"

# ===== 输出列名：重复运行时会覆盖这些列 =====
OUT_COLS = [
    "fis_l1_score",
    "fis_l2_score",
    "fis_ssim_score",
    "fis_fid_score",
    "fis_lpips_score",
    "FIS",
]


def to_float(value: object, default: Optional[float] = None) -> Optional[float]:
    """安全地把 CSV 单元格转换成 float；空值或非法值返回 default。"""
    if value is None:
        return default
    text = str(value).strip()
    if text == "":
        return default
    # 兼容百分号格式，例如 "28.3%"
    if text.endswith("%"):
        text = text[:-1].strip()
        try:
            return float(text) / 100.0
        except ValueError:
            return default
    try:
        return float(text)
    except ValueError:
        return default


def clip(x: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(x, high))


def compute_fis_values(
    l1_01: float,
    l2_01: float,
    ssim: float,
    fid: float,
    lpips: float,
    image_size: int = 224,
    channels: int = 3,
    eps: float = 8 / 255.0,
) -> Dict[str, float]:
    """根据一行的原始指标计算 FIS 及五个子分数。"""
    chw = channels * image_size * image_size

    # L1/L2 是扰动距离，越小越好；你的 L1/L2 是整张图像范数，所以用 CHW 上界归一化。
    l1_score = 1.0 - min(max(l1_01, 0.0) / (chw * eps), 1.0)
    l2_score = 1.0 - min(max(l2_01, 0.0) / (eps * math.sqrt(chw)), 1.0)

    # SSIM 越大越好，本身通常在 [0,1]
    ssim_score = clip(ssim, 0.0, 1.0)

    # FID 越小越好，且无固定上界，使用单调递减压缩函数。
    fid_score = 1.0 / (1.0 + math.log(1.0 + max(fid, 0.0)))

    # LPIPS 越小越好，通常在 [0,1] 附近。
    lpips_score = 1.0 - clip(lpips, 0.0, 1.0)

    fis = (
        0.2 * l1_score
        + 0.2 * l2_score
        + 0.2 * ssim_score
        + 0.2 * fid_score
        + 0.2 * lpips_score
    )

    return {
        "fis_l1_score": l1_score,
        "fis_l2_score": l2_score,
        "fis_ssim_score": ssim_score,
        "fis_fid_score": fid_score,
        "fis_lpips_score": lpips_score,
        "FIS": fis,
    }


def build_fieldnames(old_fieldnames: List[str]) -> List[str]:
    """
    保留原始列顺序。
    如果 FIS 相关列已经存在，则不重复新增；如果不存在，则追加到最后。
    """
    fieldnames = list(old_fieldnames)
    for col in OUT_COLS:
        if col not in fieldnames:
            fieldnames.append(col)
    return fieldnames


def update_fis_in_csv(
    input_csv: str,
    output_csv: Optional[str] = None,
    inplace: bool = False,
    col_l1: str = DEFAULT_COL_L1,
    col_l2: str = DEFAULT_COL_L2,
    col_ssim: str = DEFAULT_COL_SSIM,
    col_fid: str = DEFAULT_COL_FID,
    col_lpips: str = DEFAULT_COL_LPIPS,
    col_budget: str = DEFAULT_COL_BUDGET,
    col_image_size: str = DEFAULT_COL_IMAGE_SIZE,
    default_budget_xi: float = 8.0,
    default_image_size: int = 224,
    channels: int = 3,
    precision: int = 6,
) -> str:
    """读取 CSV，计算/更新所有 FIS 列，并写回新 CSV 或原地覆盖。"""
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"找不到输入 CSV: {input_csv}")

    if inplace:
        output_csv = input_csv
    elif output_csv is None:
        root, ext = os.path.splitext(input_csv)
        output_csv = root + "_with_fis" + ext

    with open(input_csv, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV 没有表头，无法按列名读取。")
        old_fieldnames = reader.fieldnames
        rows = list(reader)

    required_cols = [col_l1, col_l2, col_ssim, col_fid, col_lpips]
    missing_cols = [c for c in required_cols if c not in old_fieldnames]
    if missing_cols:
        raise ValueError(
            "CSV 缺少计算 FIS 必需的列: "
            + ", ".join(missing_cols)
            + f"\n当前 CSV 列名为: {old_fieldnames}"
        )

    updated = 0
    skipped = 0
    fmt = "{:0." + str(precision) + "f}"

    for row in rows:
        l1_01 = to_float(row.get(col_l1))
        l2_01 = to_float(row.get(col_l2))
        ssim = to_float(row.get(col_ssim))
        fid = to_float(row.get(col_fid))
        lpips = to_float(row.get(col_lpips))

        # 如果这一行关键指标缺失，则清空 FIS 列，避免旧值误导。
        if None in (l1_01, l2_01, ssim, fid, lpips):
            for col in OUT_COLS:
                row[col] = ""
            skipped += 1
            continue

        budget_xi = to_float(row.get(col_budget), default_budget_xi)
        image_size = to_float(row.get(col_image_size), float(default_image_size))

        if budget_xi is None or budget_xi <= 0:
            budget_xi = default_budget_xi
        if image_size is None or image_size <= 0:
            image_size = float(default_image_size)

        eps = budget_xi / 255.0
        fis_values = compute_fis_values(
            l1_01=float(l1_01),
            l2_01=float(l2_01),
            ssim=float(ssim),
            fid=float(fid),
            lpips=float(lpips),
            image_size=int(round(image_size)),
            channels=channels,
            eps=eps,
        )

        # 覆盖更新已有 FIS 列；不存在则后面写文件时自动新增。
        for col, value in fis_values.items():
            row[col] = fmt.format(value)
        updated += 1

    fieldnames = build_fieldnames(old_fieldnames)

    # 原地覆盖时，先写临时文件，再替换，避免中途出错损坏原 CSV。
    temp_output = output_csv + ".tmp" if inplace else output_csv
    with open(temp_output, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    if inplace:
        os.replace(temp_output, output_csv)

    print(f"Done. Updated rows: {updated}, skipped rows: {skipped}")
    print(f"Saved to: {output_csv}")
    return output_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read a CSV and compute/update FIS columns.")
    parser.add_argument("--input_csv", type=str, required=True, help="输入 CSV 路径")
    parser.add_argument("--output_csv", type=str, default=None, help="输出 CSV 路径；不填则自动生成 *_with_fis.csv")
    parser.add_argument("--inplace", action="store_true", help="直接覆盖原 CSV。重复运行会更新已有 FIS 列。")

    parser.add_argument("--col_l1", type=str, default=DEFAULT_COL_L1)
    parser.add_argument("--col_l2", type=str, default=DEFAULT_COL_L2)
    parser.add_argument("--col_ssim", type=str, default=DEFAULT_COL_SSIM)
    parser.add_argument("--col_fid", type=str, default=DEFAULT_COL_FID)
    parser.add_argument("--col_lpips", type=str, default=DEFAULT_COL_LPIPS)
    parser.add_argument("--col_budget", type=str, default=DEFAULT_COL_BUDGET)
    parser.add_argument("--col_image_size", type=str, default=DEFAULT_COL_IMAGE_SIZE)

    parser.add_argument("--default_budget_xi", type=float, default=8.0, help="缺少 budget_Xi 时使用的默认 0-255 扰动预算")
    parser.add_argument("--default_image_size", type=int, default=224, help="缺少 image_size 时使用的默认图像尺寸")
    parser.add_argument("--channels", type=int, default=3, help="图像通道数，默认 RGB=3")
    parser.add_argument("--precision", type=int, default=6, help="FIS 相关列保留小数位数")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    update_fis_in_csv(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        inplace=args.inplace,
        col_l1=args.col_l1,
        col_l2=args.col_l2,
        col_ssim=args.col_ssim,
        col_fid=args.col_fid,
        col_lpips=args.col_lpips,
        col_budget=args.col_budget,
        col_image_size=args.col_image_size,
        default_budget_xi=args.default_budget_xi,
        default_image_size=args.default_image_size,
        channels=args.channels,
        precision=args.precision,
    )
