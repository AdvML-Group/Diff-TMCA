#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根据 CSV 计算 / 更新 TIS。

功能：
1. 从 attack_id 中自动识别一个或多个白盒模型；
2. 计算迁移性 ASR 时自动去掉白盒模型列；
3. 支持多套指标列名，例如 avg_l2_0_1 为空时自动读取 l2_0_1；
4. 重复运行时直接覆盖已有 TIS / FIS / 子分数列，不会重复新增列。

TIS = 0.5 * ASR + 0.1 * L1_score + 0.1 * L2_score
      + 0.1 * SSIM_score + 0.1 * FID_score + 0.1 * LPIPS_score
"""

import argparse
import csv
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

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
    "swin", "vim-small", "vmamba_s",
]

QUALITY_COLUMNS = [
    "avg_linf_0_255", "avg_linf_0_1",
    "avg_l2_0_255", "avg_l2_0_1",
    "avg_l1_0_255", "avg_l1_0_1",
    "avg_psnr", "avg_ssim", "avg_ms_ssim", "avg_lpips",
    "avg_dists", "avg_fsim", "fid", "kid_mean", "kid_std",
    "linf_0_255", "linf_0_1", "l2_0_255", "l2_0_1",
    "l1_0_255", "l1_0_1", "psnr", "ssim", "lpips",
    "Max_Linf_(0-255)", "musiq-koniq_(False)",
]


def reorder_fieldnames(fieldnames: List[str]) -> List[str]:
    """输出顺序：实验 ID、迁移 ASR 均值、模型 ASR、不可察觉质量指标、其他字段。"""
    preferred = ["attack_id", "transfer_asr_avg"] + DEFAULT_MODEL_COLUMNS + ["vit_s", "vit_t"] + QUALITY_COLUMNS
    ordered = [col for col in preferred if col in fieldnames]
    return ordered + [col for col in fieldnames if col not in ordered]


# 同一个指标可能在不同脚本里保存成不同列名，这里做兼容。
METRIC_CANDIDATES = {
    "l1_01": ["avg_l1_0_1", "l1_0_1", "Avg L1   (0-1)", "Avg L1 (0-1)"],
    "l2_01": ["avg_l2_0_1", "l2_0_1", "Avg L2   (0-1)", "Avg L2 (0-1)"],
    "ssim": ["avg_ssim", "ssim", "Avg SSIM"],
    "fid": ["fid", "FID"],
    "lpips": ["avg_lpips", "lpips", "Avg LPIPS"],
    "image_size": ["image_size", "img_size"],
    "budget_xi": ["budget_Xi", "budget_xi", "eps", "epsilon"],
}

UPDATE_COLUMNS = [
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
    "tis_missing_fields",
]


# ============================================================
# 直接在代码里写路径：不想用命令行参数时，改这里即可
# ============================================================
# True  : 直接使用下面 INPUT_CSV / OUTPUT_CSV / INPLACE 等配置
# False : 使用命令行参数，例如 python compute_tis_from_csv.py --input_csv xxx.csv
USE_CODE_PATH = True

# 输入 CSV 路径。按你的实际路径修改。
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_CSV = str(SCRIPT_DIR / "attack_results" / "eval.csv")

# 输出 CSV 路径。INPLACE=False 时生效。
OUTPUT_CSV = str(SCRIPT_DIR / "attack_results" / "eval_with_tis.csv")

# 是否直接覆盖 INPUT_CSV 原文件。
INPLACE = False

# 是否不覆盖原来的 Avg 列。
# False: 会用“去掉白盒后的 transfer_asr_avg”更新 Avg
# True : 保留原 Avg，只新增 / 更新 transfer_asr_avg 和 TIS
NO_UPDATE_AVG = False

# 默认图像设置。CSV 里没有 image_size / budget_Xi 时使用这里的默认值。
CHANNELS = 3
DEFAULT_IMAGE_SIZE = 224
DEFAULT_BUDGET_XI = 8.0


def to_float(value) -> Optional[float]:
    if value is None:
        return None
    s = str(value).strip()
    if s == "" or s.lower() in {"nan", "none", "null"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def fmt(value: Optional[float], ndigits: int = 6) -> str:
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return ""
    return f"{value:.{ndigits}f}"


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def normalize_asr(x: Optional[float]) -> Optional[float]:
    if x is None:
        return None
    # 如果 ASR 大于 1，认为是百分数，例如 28.36 -> 0.2836
    if x > 1.0:
        x = x / 100.0
    return clamp01(x)


def get_first_numeric(row: Dict[str, str], candidates: Iterable[str]) -> Tuple[Optional[float], Optional[str]]:
    for col in candidates:
        if col in row:
            v = to_float(row.get(col))
            if v is not None:
                return v, col
    return None, None


def detect_whitebox_models(attack_id: str, model_columns: Iterable[str]) -> List[str]:
    """
    从 attack_id 中识别一个或多个白盒模型。
    例如：
      attack_resnet50_ddim1000 -> [resnet50]
      RL_LD_resnet50_mobile_v2_ddim10 -> [resnet50, mobile_v2]

    使用从长到短匹配，避免 convnext_tiny 被同时误匹配成 convnext。
    """
    attack_id = str(attack_id or "")
    models_sorted = sorted(model_columns, key=len, reverse=True)

    matches = []  # (start, end, model)
    occupied = []

    for model in models_sorted:
        pattern = re.compile(r"(^|[_\-])" + re.escape(model) + r"($|[_\-])")
        for m in pattern.finditer(attack_id):
            start = m.start(0)
            end = m.end(0)
            # 只取真正 model 的 span，去掉前后分隔符，便于重叠判断
            token_start = start + (1 if m.group(1) else 0)
            token_end = end - (1 if m.group(2) else 0)
            overlap = any(not (token_end <= a or token_start >= b) for a, b in occupied)
            if overlap:
                continue
            occupied.append((token_start, token_end))
            matches.append((token_start, token_end, model))

    matches.sort(key=lambda x: x[0])
    return [m[2] for m in matches]


def compute_transfer_asr(row: Dict[str, str], model_cols: List[str], whiteboxes: List[str]) -> Tuple[Optional[float], int]:
    use_cols = [c for c in model_cols if c not in set(whiteboxes)]
    vals = []
    for c in use_cols:
        v = to_float(row.get(c))
        if v is not None:
            vals.append(v)
    if not vals:
        return None, 0
    return sum(vals) / len(vals), len(vals)


def compute_one_row(row: Dict[str, str], model_cols: List[str], channels: int, default_image_size: float, default_budget_xi: float, update_avg: bool) -> Dict[str, str]:
    out = dict(row)

    attack_id = out.get("attack_id", "")
    whiteboxes = detect_whitebox_models(attack_id, model_cols)
    whitebox_vals = []
    for m in whiteboxes:
        v = to_float(out.get(m))
        if v is not None:
            whitebox_vals.append(f"{m}={v:.6f}")
        else:
            whitebox_vals.append(f"{m}=")

    transfer_avg_raw, transfer_count = compute_transfer_asr(out, model_cols, whiteboxes)

    # ASR 优先使用去掉白盒后的迁移平均；如果无法计算，再退回 Avg 列。
    asr_raw = transfer_avg_raw
    if asr_raw is None:
        asr_raw = to_float(out.get("Avg"))
    asr_score = normalize_asr(asr_raw)

    # 读取不可察觉指标，支持 avg_* 和非 avg_* 两套列名。
    l1_01, l1_col = get_first_numeric(out, METRIC_CANDIDATES["l1_01"])
    l2_01, l2_col = get_first_numeric(out, METRIC_CANDIDATES["l2_01"])
    ssim, ssim_col = get_first_numeric(out, METRIC_CANDIDATES["ssim"])
    fid, fid_col = get_first_numeric(out, METRIC_CANDIDATES["fid"])
    lpips, lpips_col = get_first_numeric(out, METRIC_CANDIDATES["lpips"])
    image_size, _ = get_first_numeric(out, METRIC_CANDIDATES["image_size"])
    budget_xi, _ = get_first_numeric(out, METRIC_CANDIDATES["budget_xi"])

    if image_size is None:
        image_size = default_image_size
    if budget_xi is None:
        budget_xi = default_budget_xi

    missing = []
    if asr_score is None:
        missing.append("ASR/Avg/model_ASR")
    if l1_01 is None:
        missing.append("avg_l1_0_1/l1_0_1")
    if l2_01 is None:
        missing.append("avg_l2_0_1/l2_0_1")
    if ssim is None:
        missing.append("avg_ssim/ssim")
    if fid is None:
        missing.append("fid/FID")
    if lpips is None:
        missing.append("avg_lpips/lpips")

    out["whitebox_model"] = ";".join(whiteboxes)
    out["whitebox_asr"] = ";".join(whitebox_vals)
    out["transfer_asr_avg"] = fmt(transfer_avg_raw, 6)
    out["transfer_asr_count"] = str(transfer_count) if transfer_count else ""

    if update_avg and transfer_avg_raw is not None:
        out["Avg"] = fmt(transfer_avg_raw, 6)

    if missing:
        out["tis_asr_score"] = fmt(asr_score, 6) if asr_score is not None else ""
        out["tis_l1_score"] = ""
        out["tis_l2_score"] = ""
        out["tis_ssim_score"] = ""
        out["tis_fid_score"] = ""
        out["tis_lpips_score"] = ""
        out["FIS"] = ""
        out["TIS"] = ""
        out["tis_missing_fields"] = ";".join(missing)
        return out

    eps = budget_xi / 255.0
    chw = channels * image_size * image_size

    if eps <= 0 or chw <= 0:
        out["tis_missing_fields"] = "invalid eps/image_size"
        return out

    l1_score = 1.0 - clamp01(l1_01 / (chw * eps))
    l2_score = 1.0 - clamp01(l2_01 / (eps * math.sqrt(chw)))
    ssim_score = clamp01(ssim)
    fid_score = 1.0 / (1.0 + math.log1p(max(fid, 0.0)) / 20)
    lpips_score = 1.0 - clamp01(lpips)

    fis = 0.2 * (l1_score + l2_score + ssim_score + fid_score + lpips_score)
    tis = 0.5 * asr_score + 0.1 * (l1_score + l2_score + ssim_score + fid_score + lpips_score)

    out["tis_asr_score"] = fmt(asr_score, 6)
    out["tis_l1_score"] = fmt(l1_score, 6)
    out["tis_l2_score"] = fmt(l2_score, 6)
    out["tis_ssim_score"] = fmt(ssim_score, 6)
    out["tis_fid_score"] = fmt(fid_score, 6)
    out["tis_lpips_score"] = fmt(lpips_score, 6)
    out["FIS"] = fmt(fis, 6)
    out["TIS"] = fmt(tis, 6)
    out["tis_missing_fields"] = ""
    return out


def run_compute_tis(
    input_csv: str,
    output_csv: Optional[str] = None,
    inplace: bool = False,
    channels: int = 3,
    default_image_size: float = 224,
    default_budget_xi: float = 8.0,
    no_update_avg: bool = False,
) -> None:
    """读取 CSV，计算 / 更新 TIS 列，并写回文件。"""
    with open(input_csv, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    model_cols = [m for m in DEFAULT_MODEL_COLUMNS if m in fieldnames]

    out_rows = [
        compute_one_row(
            row,
            model_cols=model_cols,
            channels=channels,
            default_image_size=default_image_size,
            default_budget_xi=default_budget_xi,
            update_avg=not no_update_avg,
        )
        for row in rows
    ]

    # 补齐计算结果列，再统一排列输出列；已有列不会重复添加。
    for c in UPDATE_COLUMNS:
        if c not in fieldnames:
            fieldnames.append(c)
    fieldnames = reorder_fieldnames(fieldnames)

    if inplace:
        save_path = input_csv
    elif output_csv:
        save_path = output_csv
    else:
        root, ext = os.path.splitext(input_csv)
        save_path = root + "_with_tis" + ext

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out_rows)

    ok = sum(1 for r in out_rows if r.get("TIS", "") != "")
    skipped = len(out_rows) - ok
    print(f"Saved CSV with updated TIS columns to: {save_path}")
    print(f"Computed TIS rows: {ok}; skipped rows: {skipped}")


def main():
    # ------------------------------------------------------------
    # 默认：直接使用代码里写好的路径，不需要命令行参数。
    # 你只需要改文件顶部的 INPUT_CSV / OUTPUT_CSV / INPLACE。
    # ------------------------------------------------------------
    if USE_CODE_PATH and len(sys.argv) == 1:
        run_compute_tis(
            input_csv=INPUT_CSV,
            output_csv=OUTPUT_CSV,
            inplace=INPLACE,
            channels=CHANNELS,
            default_image_size=DEFAULT_IMAGE_SIZE,
            default_budget_xi=DEFAULT_BUDGET_XI,
            no_update_avg=NO_UPDATE_AVG,
        )
        return

    # ------------------------------------------------------------
    # 如果你仍然想用命令行，也可以：
    # python compute_tis_from_csv.py --input_csv xxx.csv --output_csv yyy.csv
    # ------------------------------------------------------------
    parser = argparse.ArgumentParser(description="Read CSV and compute/update TIS columns.")
    parser.add_argument("--input_csv", type=str, required=True, help="输入 CSV 路径")
    parser.add_argument("--output_csv", type=str, default=None, help="输出 CSV 路径；不指定且非 inplace 时自动加 _with_tis")
    parser.add_argument("--inplace", action="store_true", help="直接覆盖原 CSV")
    parser.add_argument("--channels", type=int, default=CHANNELS, help="图像通道数，默认 3")
    parser.add_argument("--default_image_size", type=float, default=DEFAULT_IMAGE_SIZE, help="缺少 image_size 列时使用的默认尺寸")
    parser.add_argument("--default_budget_xi", type=float, default=DEFAULT_BUDGET_XI, help="缺少 budget_Xi 列时使用的默认扰动预算")
    parser.add_argument("--no_update_avg", action="store_true", help="不覆盖原 Avg 列，只新增 transfer_asr_avg")
    args = parser.parse_args()

    run_compute_tis(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        inplace=args.inplace,
        channels=args.channels,
        default_image_size=args.default_image_size,
        default_budget_xi=args.default_budget_xi,
        no_update_avg=args.no_update_avg,
    )


if __name__ == "__main__":
    main()
