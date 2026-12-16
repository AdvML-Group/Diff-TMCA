# -*- coding: utf-8 -*-
"""
根据输入的实验 id 合并三张评估表：
1) result_LD.csv：使用 attack_id 匹配
2) transfer_LD.csv：使用 attack_id 匹配
3) other_metrics.csv：使用 examples 匹配，并在合并前重命名为 attack_id

运行示例：
python merge_eval_by_id.py --id RL_LD_resnet50_ddim1000
python merge_eval_by_id.py --id RL_LD_resnet50_ddim1000 --out eval.csv
python merge_eval_by_id.py --id RL_LD_resnet50_ddim1000 --result result_LD.csv --transfer transfer_LD.csv --other other_metrics.csv --out eval.csv
"""

import argparse
import os
from typing import Dict, List, Tuple

import pandas as pd


# transfer_LD.csv 中这些列不是目标模型 ASR 列
TRANSFER_NON_ASR_COLS = {
    "attack_id",
    "attack_method",
    "timestep_respacing",
    "model_name",
    "run_time",
    "runtime_sec",
    "avg_linf_0_255",
    "avg_linf_0_1",
    "avg_l2_0_255",
    "avg_l2_0_1",
    "avg_psnr",
    "avg_ssim",
    "avg_lpips",
    "fid",
    "attack_type",
    "noise_schedule",
    "classifier_scale",
    "use_ddim",
    "manual_seed",
    "eta",
    "batch_size",
    "budget_Xi",
    "image_size",
    "enable_lookahead",
    "lookahead_beta",
    "lookahead_k",
    "lookahead_alpha",
    "enable_transfer",
    "transfer_aug_num",
    "transfer_diversity_prob",
    "transfer_resize_rate",
    "transfer_random_flip",
    "transfer_lambda",
}

# other_metrics.csv 的列名比较长，这里统一改成更适合后续处理的列名
OTHER_RENAME = {
    "examples": "attack_id",
    "Avg L1   (0-255)": "avg_l1_0_255",
    "Avg L1   (0-1)": "avg_l1_0_1",
    "Avg MS-SSIM": "avg_ms_ssim",
    "Avg DISTS": "avg_dists",
    "Avg FSIM": "avg_fsim",
    "KID Mean": "kid_mean",
    "KID Std": "kid_std",
}

# 希望输出时 ASR 指标放在一起，不可察觉指标放在一起
BASIC_COLS = [
    "attack_id",
    "attack_method",
    "timestep_respacing",
    "model_name",
    "runtime_sec",
    "run_time",
]

QUALITY_COLS = [
    "avg_linf_0_255",
    "avg_linf_0_1",
    "avg_l2_0_255",
    "avg_l2_0_1",
    "avg_l1_0_255",
    "avg_l1_0_1",
    "avg_psnr",
    "avg_ssim",
    "avg_ms_ssim",
    "avg_lpips",
    "avg_dists",
    "avg_fsim",
    "fid",
    "kid_mean",
    "kid_std",
]


def read_csv_safely(path: str) -> pd.DataFrame:
    """读取 CSV，并把空字符串统一视为缺失值。"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到文件：{path}")
    return pd.read_csv(path)


def normalize_key(df: pd.DataFrame, key_col: str) -> pd.DataFrame:
    """把主键列转成字符串，避免数字/字符串类型不一致导致匹配失败。"""
    df = df.copy()
    if key_col not in df.columns:
        raise KeyError(f"表中没有主键列：{key_col}，实际列名为：{list(df.columns)}")
    df[key_col] = df[key_col].astype(str).str.strip()
    return df


def filter_by_id(df: pd.DataFrame, key_col: str, exp_id: str) -> pd.DataFrame:
    """按照输入 id 过滤指定表。"""
    df = normalize_key(df, key_col)
    exp_id = str(exp_id).strip()
    return df[df[key_col] == exp_id].copy()


def get_transfer_asr_cols(transfer_df: pd.DataFrame) -> List[str]:
    """
    自动识别 transfer_LD.csv 中的目标模型 ASR 列。
    优先规则：排除配置列、质量指标列后剩下的数值列。
    """
    asr_cols = []
    for col in transfer_df.columns:
        if col in TRANSFER_NON_ASR_COLS:
            continue
        # 只把可以转换成数值的列作为 ASR 列
        numeric_col = pd.to_numeric(transfer_df[col], errors="coerce")
        if numeric_col.notna().any():
            asr_cols.append(col)
    return asr_cols


def merge_two_tables(left: pd.DataFrame, right: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """
    按 attack_id 外连接两张表。
    如果出现重名列，优先保留 left 中已有值；left 缺失时用 right 补充。
    """
    if left.empty:
        return right.copy()
    if right.empty:
        return left.copy()

    merged = pd.merge(left, right, on="attack_id", how="outer", suffixes=("", suffix))

    suffix_cols = [c for c in merged.columns if c.endswith(suffix)]
    for suffixed_col in suffix_cols:
        base_col = suffixed_col[: -len(suffix)]
        if base_col in merged.columns:
            merged[base_col] = merged[base_col].combine_first(merged[suffixed_col])
            merged.drop(columns=[suffixed_col], inplace=True)
        else:
            merged.rename(columns={suffixed_col: base_col}, inplace=True)

    return merged


def calc_transfer_avg(row: pd.Series, asr_cols: List[str]):
    """
    计算迁移性 ASR 均值 Avg。
    注意：排除白盒模型，也就是排除 model_name 对应的那一列。
    """
    source_model = row.get("model_name", None)
    if pd.isna(source_model):
        source_model = ""
    source_model = str(source_model).strip()

    values = []
    for col in asr_cols:
        # 不计算自己本身对应的白盒 ASR
        if col == source_model:
            continue
        value = pd.to_numeric(row.get(col, pd.NA), errors="coerce")
        if pd.notna(value):
            values.append(float(value))

    if len(values) == 0:
        return pd.NA
    return sum(values) / len(values)


def reorder_columns(df: pd.DataFrame, asr_cols: List[str]) -> pd.DataFrame:
    """整理输出列顺序：基础信息 -> ASR -> 不可察觉指标 -> 其他参数。"""
    asr_section = ["untarget_asr", "Avg"] + asr_cols
    preferred = BASIC_COLS + asr_section + QUALITY_COLS

    # 即使某个 id 只在部分表中出现，也补齐这些列，方便后续表头保持稳定。
    for col in preferred:
        if col not in df.columns:
            df[col] = pd.NA

    remaining = [c for c in df.columns if c not in preferred]
    return df[preferred + remaining]


def build_eval_by_id(
    exp_id: str,
    result_path: str = "result_LD.csv",
    transfer_path: str = "transfer_LD.csv",
    other_path: str = "other_metrics.csv",
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    输入一个 id，返回该 id 在三张表中合并后的结果。

    匹配规则：
    - result_LD.csv: attack_id == exp_id
    - transfer_LD.csv: attack_id == exp_id
    - other_metrics.csv: examples == exp_id
    """
    result_df = read_csv_safely(result_path)
    transfer_df = read_csv_safely(transfer_path)
    other_df = read_csv_safely(other_path)

    transfer_asr_cols = get_transfer_asr_cols(transfer_df)

    result_hit = filter_by_id(result_df, "attack_id", exp_id)
    transfer_hit = filter_by_id(transfer_df, "attack_id", exp_id)
    other_hit = filter_by_id(other_df, "examples", exp_id)
    other_hit = other_hit.rename(columns=OTHER_RENAME)

    counts = {
        "result_LD.csv": len(result_hit),
        "transfer_LD.csv": len(transfer_hit),
        "other_metrics.csv": len(other_hit),
    }

    if result_hit.empty and transfer_hit.empty and other_hit.empty:
        raise ValueError(
            f"三张表中都没有找到 id={exp_id!r}。\n"
            "请确认：result_LD.csv/transfer_LD.csv 中是否存在 attack_id，"
            "以及 other_metrics.csv 中是否存在 examples。"
        )

    merged = pd.DataFrame({"attack_id": [str(exp_id).strip()]})
    merged = merge_two_tables(merged, result_hit, "__result")
    merged = merge_two_tables(merged, transfer_hit, "__transfer")
    merged = merge_two_tables(merged, other_hit, "__other")

    # 计算 Avg：所有存在的目标模型 ASR 的均值，排除 model_name 对应的白盒模型列
    merged["Avg"] = merged.apply(lambda row: calc_transfer_avg(row, transfer_asr_cols), axis=1)

    # 统一输出列顺序
    merged = reorder_columns(merged, transfer_asr_cols)

    return merged, counts


def main():
    parser = argparse.ArgumentParser(description="根据输入 id 合并 result/transfer/other 三张评估表。")
    parser.add_argument("--id", required=True, help="实验 id：匹配 attack_id / examples。")
    parser.add_argument("--result", default="result_LD.csv", help="result_LD.csv 路径。")
    parser.add_argument("--transfer", default="transfer_LD.csv", help="transfer_LD.csv 路径。")
    parser.add_argument("--other", default="other_metrics.csv", help="other_metrics.csv 路径。")
    parser.add_argument("--out", default="eval.csv", help="输出 CSV 路径，默认 eval.csv。")
    args = parser.parse_args()

    merged, counts = build_eval_by_id(
        exp_id=args.id,
        result_path=args.result,
        transfer_path=args.transfer,
        other_path=args.other,
    )

    merged.to_csv(args.out, index=False, encoding="utf-8-sig")

    print("合并完成！")
    print(f"输入 id: {args.id}")
    print(f"result_LD.csv 命中行数: {counts['result_LD.csv']}")
    print(f"transfer_LD.csv 命中行数: {counts['transfer_LD.csv']}")
    print(f"other_metrics.csv 命中行数: {counts['other_metrics.csv']}")
    print(f"输出文件: {args.out}")

    if pd.isna(merged.loc[0, "Avg"]):
        print("提示：Avg 为空，通常是因为该 id 没有在 transfer_LD.csv 中找到目标模型 ASR 数据。")
    else:
        print(f"Avg = {merged.loc[0, 'Avg']:.4f}")


if __name__ == "__main__":
    main()
