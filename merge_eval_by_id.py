# -*- coding: utf-8 -*-
"""
根据一个或多个实验 id，合并三张评估表并写入 attack_results/eval.csv。
写入后自动从完整的 eval.csv 刷新 eval_with_tis.csv。

匹配规则：
1) result_LD.csv：    attack_id == id
2) transfer_LD.csv：  attack_id == id
3) other_metrics.csv：examples  == id

重复运行同一个 id 时：
- 如果 eval.csv 中已经存在该 attack_id，则更新旧行；
- 如果不存在，则追加新行。

最常用方式：
直接在下面 USER_IDS 里面写多个 id，然后运行：
python merge_eval_by_id.py

也可以命令行临时指定：
python merge_eval_by_id.py --id RL_LD_mobile_v2_ddim10
python merge_eval_by_id.py --ids RL_LD_mobile_v2_ddim10 RL_LD_resnet50_ddim100
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import pandas as pd

from compute_tis_from_csv import run_compute_tis


# ============================================================
# 你想查哪些 id，就在这里写。
# 直接点 PyCharm 运行按钮时，会默认处理这里的所有 id。
# ============================================================
USER_IDS = [
    "attack_resnet50_ddim1000",
    "attack_resnet50_ddim100",
    "attack_resnet50_ddim10",
    "attack_mobile_v2_ddim1000",
    "attack_mobile_v2_ddim100",
    "attack_mobile_v2_ddim10",
    "attack_vit_b_16_ddim1000",
    "attack_vit_b_16_ddim100",
    "attack_vit_b_16_ddim10",
    "attack_pit_b_ddim1000",
    "attack_pit_b_ddim100",
    "attack_pit_b_ddim10",

    "LD_resnet50_ddim1000",
    "LD_resnet50_ddim100",
    "LD_resnet50_ddim10",
    "LD_mobile_v2_ddim1000",
    "LD_mobile_v2_ddim100",
    "LD_mobile_v2_ddim10",
    "LD_vit_b_16_ddim1000",
    "LD_vit_b_16_ddim100",
    "LD_vit_b_16_ddim10",
    "LD_pit_b_ddim1000",
    "LD_pit_b_ddim100",
    "LD_pit_b_ddim10",

    "LD_Ens_resnet50_mobile_v3_large_densenet121_ddim1000",
    "LD_Ens_resnet50_mobile_v3_large_densenet121_ddim100",
    "LD_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
    "attack_Ens_resnet50_mobile_v3_large_densenet121_ddim1000",
    "attack_Ens_resnet50_mobile_v3_large_densenet121_ddim100",
    "attack_Ens_resnet50_mobile_v3_large_densenet121_ddim10",

    "r-SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim1000",
    "r-SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim100",
    "r-SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
    "SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim1000",
    "SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim100",
    "SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim10",

    "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim1000",
    "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim500",
    "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim100",
    "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim50",
    "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
    "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim1000",
    "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim100",
    "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim10",

    "LD_Ens_SLIC_resnet50_mobile_v3_large_densenet121_ddim1000",
    "LD_Ens_SLIC_resnet50_mobile_v3_large_densenet121_ddim500",
    "LD_Ens_SLIC_resnet50_mobile_v3_large_densenet121_ddim100",
    "LD_Ens_SLIC_resnet50_mobile_v3_large_densenet121_ddim50",
    "LD_Ens_SLIC_resnet50_mobile_v3_large_densenet121_ddim10",

    "LD_Ens_SLIC_GradCAM_resnet50_mobile_v3_large_densenet121_ddim1000",
    "LD_Ens_SLIC_GradCAM_resnet50_mobile_v3_large_densenet121_ddim500",
    "LD_Ens_SLIC_GradCAM_resnet50_mobile_v3_large_densenet121_ddim100",
    "LD_Ens_SLIC_GradCAM_resnet50_mobile_v3_large_densenet121_ddim50",
    "LD_Ens_SLIC_GradCAM_resnet50_mobile_v3_large_densenet121_ddim10",

    "LD_DCR_resnet50_ddim1000",
    "LD_DCR_resnet50_ddim100",
    "LD_DCR_resnet50_ddim10",

    "LD_DCR_mobile_v2_ddim1000",
    "LD_DCR_mobile_v2_ddim100",
    "LD_DCR_mobile_v2_ddim10",

    "Sparse_Ens_LD_resnet50_mobile_v3_large_densenet121_ddim1000",
    "Sparse_Ens_LD_resnet50_mobile_v3_large_densenet121_ddim100",
    "Sparse_Ens_LD_resnet50_mobile_v3_large_densenet121_ddim10",

    "Sparse_Ens_LD_mobile_v2_inception_v4_resnet18_ddim1000",
    "Sparse_Ens_LD_mobile_v2_inception_v4_resnet18_ddim100",
    "Sparse_Ens_LD_mobile_v2_inception_v4_resnet18_ddim10",

    "Pixel_resnet50_ddim10",
    "Block_resnet50_ddim10",
    "Joint_resnet50_ddim10",
    "Slic_resnet50_ddim10",
    "Slic_single_resnet50_ddim10",

    "Pixel_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
    "Block_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
    "Joint_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
    "Slic_single_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
    
    "Diff_TMCA_resnet50_ddim1000",
    "Diff_TMCA_resnet50_ddim100",
    "Diff_TMCA_resnet50_ddim10",
    "Diff_TMCA_mobile_v2_ddim1000",
    "Diff_TMCA_mobile_v2_ddim100",
    "Diff_TMCA_mobile_v2_ddim10",
    
    "Diff_TMCA_vit_b_16_ddim1000",
    "Diff_TMCA_vit_b_16_ddim100",
    "Diff_TMCA_vit_b_16_ddim10",
    "Diff_TMCA_pit_b_ddim1000",
    "Diff_TMCA_pit_b_ddim100",
    "Diff_TMCA_pit_b_ddim10",
    
    "attack_vim-small_ddim1000",
    "attack_vim-small_ddim100",
    "attack_vim-small_ddim10",
    "Diff_TMCA_vim-small_ddim1000",
    "Diff_TMCA_vim-small_ddim100",
    "Diff_TMCA_vim-small_ddim10",

    "advad_Multi-view_resnet50_ddim10",
    "advad_Temporal-Smoothing_resnet50_ddim10",
    
    
    "lambda_0.5_resnet50_ddim10",
    "lambda_0.4_resnet50_ddim10",
    "lambda_0.3_resnet50_ddim10",
    "lambda_0.2_resnet50_ddim10",
    "lambda_0.1_resnet50_ddim10",
    "lambda_0_resnet50_ddim10",
        
    "M_8_resnet50_ddim10",
    "M_6_resnet50_ddim10",
    "M_4_resnet50_ddim10",
    "M_2_resnet50_ddim10",
    "M_1_resnet50_ddim10",
        
    "beta_0.30_resnet50_ddim10",
    "beta_0.25_resnet50_ddim10",
    "beta_0.20_resnet50_ddim10",
    "beta_0.15_resnet50_ddim10",
    "beta_0.10_resnet50_ddim10",
    "beta_0.05_resnet50_ddim10",
    "beta_0_resnet50_ddim10",
        
    "alpha_0.9_resnet50_ddim10",
    "alpha_0.7_resnet50_ddim10",
    "alpha_0.5_resnet50_ddim10",
    "alpha_0.3_resnet50_ddim10",
    "alpha_0.1_resnet50_ddim10",
        
    "k_10_resnet50_ddim10",
    "k_9_resnet50_ddim10",
    "k_8_resnet50_ddim10",
    "k_7_resnet50_ddim10",
    "k_6_resnet50_ddim10",
    "k_5_resnet50_ddim10",
    "k_4_resnet50_ddim10",
    "k_3_resnet50_ddim10",
    "k_2_resnet50_ddim10",
    "k_1_resnet50_ddim10",
    
    "Diff_TMCA_EM_resnet50_mobile_v3_large_densenet121_ddim1000",
    "Diff_TMCA_EM_resnet50_mobile_v3_large_densenet121_ddim500",
    "Diff_TMCA_EM_resnet50_mobile_v3_large_densenet121_ddim100",
    "Diff_TMCA_EM_resnet50_mobile_v3_large_densenet121_ddim50",
    "Diff_TMCA_EM_resnet50_mobile_v3_large_densenet121_ddim10",
    
    "ssah_resnet50",
    "ssah_mobile_v2",
    "ssah_vit_b",
    "ssah_pit_b",
        
    "advdrop_resnet50",
    "advdrop_mobile_v2",
    "advdrop_vit_b",
    "advdrop_pit_b",
    
    "percal_resnet50",
    "percal_mobile_v2",
    "percal_vit_b",
    "percal_pit_b",
        
    "autoattack_resnet50",
    "autoattack_mobile_v2",
    "autoattack_vit_b",
    "autoattack_pit_b",
    
]


# ============================================================
# 所有可能的模型 ASR 列。
# Avg 只会遍历这个列表：
# 1) 当前 transfer_LD.csv 中存在该列；
# 2) 当前 id 这一行该列有有效数值；
# 3) 该列不是白盒模型 model_name；
# 满足以上条件才参与 Avg。
# ============================================================
ALL_MODELS = [
    "resnet50",
    "resnet18",
    "resnet34",
    "resnet101",
    "resnet152",

    "vgg19",
    "vgg11",
    "vgg13",
    "vgg16",

    "densenet121",
    "densenet161",
    "densenet169",
    "densenet201",

    "mobile_v2",
    "mobile_v3_small",
    "mobile_v3_large",

    "wrn50",
    "wrn101",
    "resnext50",
    "resnext101",

    "efficientnet_b0",
    "efficientnet_b1",
    "efficientnet_b2",
    "efficientnet_b3",
    "efficientnet_b4",

    "inception_v3",
    "inception_v4",
    "inception_resnet_v2",
    "googlenet",

    "convnext",
    "convnext_tiny",
    "convnext_small",
    "convnext_large",

    "vit_b_16",
    "vit_l_16",

    "deit_tiny",
    "deit_small",
    "deit_base",

    "pit_b",

    "cait_s24",
    "visformer",
    "levit",

    "convit_tiny",
    "convit_small",
    "convit_base",

    "swin",
    "vim-small",
]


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

BASIC_COLS = [
    "attack_id",
    "attack_method",
    "timestep_respacing",
    "model_name",
    "runtime_sec",
    "run_time",
]

ASR_COLS = [
    "transfer_asr_avg",
] + ALL_MODELS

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


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULT_PATH = SCRIPT_DIR / "attack_results" / "result_LD.csv"
DEFAULT_TRANSFER_PATH = SCRIPT_DIR / "attack_results" / "transfer_LD.csv"
DEFAULT_OTHER_PATH = SCRIPT_DIR / "attack_results" / "other_metrics.csv"
DEFAULT_OUT_PATH = SCRIPT_DIR / "attack_results" / "eval.csv"


def resolve_path(path_like: str) -> Path:
    """把路径解析成绝对路径。相对路径默认相对于当前脚本所在目录。"""
    path = Path(path_like)
    if path.is_absolute():
        return path
    return SCRIPT_DIR / path


def read_csv_safely(path: Path) -> pd.DataFrame:
    """读取 CSV。"""
    if not path.exists():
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


def keep_one_row(df: pd.DataFrame, table_name: str, exp_id: str) -> pd.DataFrame:
    """
    每个 id 理论上只应该命中一行。
    如果命中多行，为了避免输出重复 attack_id，这里保留最后一行。
    """
    if len(df) <= 1:
        return df
    print(f"警告：{table_name} 中 id={exp_id} 命中 {len(df)} 行，将保留最后一行。")
    return df.tail(1).copy()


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


_EMPTY_STRINGS = {"", "nan", "none", "null", "na", "n/a", "-", "--"}


def to_valid_float(value) -> Optional[float]:
    """空值不参与均值；只有能转成数字的值才返回 float。"""
    if pd.isna(value):
        return None
    if isinstance(value, str):
        value = value.strip()
        if value.lower() in _EMPTY_STRINGS:
            return None
    numeric_value = pd.to_numeric(value, errors="coerce")
    if pd.isna(numeric_value):
        return None
    return float(numeric_value)


def calc_transfer_avg(row: pd.Series, debug: bool = False) -> Tuple[object, List[str], List[str], List[str], List[str]]:
    """
    计算迁移性 ASR 均值 Avg。

    只遍历 ALL_MODELS。
    排除白盒模型，即 model_name 对应的那一列。
    空值、缺失列、非数值都不参与平均。
    """
    source_model = row.get("model_name", "")
    if pd.isna(source_model):
        source_model = ""
    source_model = str(source_model).strip()

    values = []
    used_models = []
    skipped_whitebox = []
    skipped_empty = []
    skipped_missing = []

    for model in ALL_MODELS:
        if model == source_model:
            skipped_whitebox.append(model)
            continue

        if model not in row.index:
            skipped_missing.append(model)
            continue

        value = to_valid_float(row.get(model, None))
        if value is None:
            skipped_empty.append(model)
            continue

        values.append(value)
        used_models.append(model)

    avg = pd.NA if len(values) == 0 else sum(values) / len(values)
    return avg, used_models, skipped_whitebox, skipped_empty, skipped_missing


def reorder_columns(df: pd.DataFrame) -> pd.DataFrame:
    """整理输出列顺序：基础信息 -> transfer_asr_avg -> 模型ASR -> 不可察觉指标 -> 其他字段。"""
    preferred = BASIC_COLS + ASR_COLS + QUALITY_COLS + ["untarget_asr", "Avg"]

    for col in preferred:
        if col not in df.columns:
            df[col] = pd.NA

    remaining = [c for c in df.columns if c not in preferred]
    return df[preferred + remaining]


def build_eval_by_id(
    exp_id: str,
    result_path: Path,
    transfer_path: Path,
    other_path: Path,
    debug_avg: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, int], Dict[str, object]]:
    """
    输入一个 id，返回该 id 在三张表中合并后的结果。
    """
    result_df = read_csv_safely(result_path)
    transfer_df = read_csv_safely(transfer_path)
    other_df = read_csv_safely(other_path)

    result_hit = filter_by_id(result_df, "attack_id", exp_id)
    transfer_hit = filter_by_id(transfer_df, "attack_id", exp_id)
    other_hit = filter_by_id(other_df, "examples", exp_id)

    counts = {
        "result_LD.csv": len(result_hit),
        "transfer_LD.csv": len(transfer_hit),
        "other_metrics.csv": len(other_hit),
    }

    result_hit = keep_one_row(result_hit, "result_LD.csv", exp_id)
    transfer_hit = keep_one_row(transfer_hit, "transfer_LD.csv", exp_id)
    other_hit = keep_one_row(other_hit, "other_metrics.csv", exp_id)
    other_hit = other_hit.rename(columns=OTHER_RENAME)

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

    avg, used_models, skipped_whitebox, skipped_empty, skipped_missing = calc_transfer_avg(
        merged.iloc[0], debug=debug_avg
    )
    merged["Avg"] = avg
    merged["transfer_asr_avg"] = avg

    merged = reorder_columns(merged)

    avg_info = {
        "Avg": avg,
        "used_models": used_models,
        "skipped_whitebox": skipped_whitebox,
        "skipped_empty": skipped_empty,
        "skipped_missing": skipped_missing,
    }

    return merged, counts, avg_info


def upsert_rows_to_csv(new_rows: pd.DataFrame, out_path: Path) -> Tuple[str, int, int]:
    """
    把 new_rows 写入 eval.csv。
    如果已有相同 attack_id，则更新；否则追加。
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    new_rows = new_rows.copy()
    new_rows["attack_id"] = new_rows["attack_id"].astype(str).str.strip()
    new_ids = set(new_rows["attack_id"].tolist())

    if out_path.exists():
        old_df = pd.read_csv(out_path)
        if "attack_id" not in old_df.columns:
            raise KeyError(f"已有输出文件 {out_path} 中没有 attack_id 列，无法更新。")
        old_df["attack_id"] = old_df["attack_id"].astype(str).str.strip()
        before_rows = len(old_df)
        old_keep = old_df[~old_df["attack_id"].isin(new_ids)].copy()
        mode = "更新已有 eval.csv"
    else:
        old_keep = pd.DataFrame()
        before_rows = 0
        mode = "新建 eval.csv"

    # 对齐新旧列，避免 concat 后列丢失。
    all_cols = list(dict.fromkeys(list(old_keep.columns) + list(new_rows.columns)))
    for col in all_cols:
        if col not in old_keep.columns:
            old_keep[col] = pd.NA
        if col not in new_rows.columns:
            new_rows[col] = pd.NA

    final_df = pd.concat([old_keep[all_cols], new_rows[all_cols]], ignore_index=True)
    final_df = reorder_columns(final_df)
    final_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    return mode, before_rows, len(final_df)


def get_ids_from_args(args) -> List[str]:
    """
    id 优先级：
    1) --ids id1 id2 id3
    2) --id single_id
    3) 代码顶部 USER_IDS
    """
    if args.ids:
        ids = args.ids
    elif args.id:
        ids = [args.id]
    else:
        ids = USER_IDS

    ids = [str(x).strip() for x in ids if str(x).strip()]
    if not ids:
        raise ValueError(
            "没有提供任何 id。你可以在代码顶部 USER_IDS 中填写，"
            "或者运行时使用 --id / --ids 参数。"
        )
    return ids


def main():
    parser = argparse.ArgumentParser(description="根据一个或多个 id 合并 result/transfer/other 三张评估表。")
    parser.add_argument("--id", default=None, help="单个实验 id：匹配 attack_id / examples。")
    parser.add_argument("--ids", nargs="*", default=None, help="多个实验 id，用空格分隔。")
    parser.add_argument("--result", default=str(DEFAULT_RESULT_PATH), help="result_LD.csv 路径。")
    parser.add_argument("--transfer", default=str(DEFAULT_TRANSFER_PATH), help="transfer_LD.csv 路径。")
    parser.add_argument("--other", default=str(DEFAULT_OTHER_PATH), help="other_metrics.csv 路径。")
    parser.add_argument("--out", default=str(DEFAULT_OUT_PATH), help="输出 CSV 路径，默认 attack_results/eval.csv。")
    parser.add_argument("--debug_avg", action="store_true", help="打印 Avg 参与平均的模型。")
    args = parser.parse_args()

    exp_ids = get_ids_from_args(args)
    result_path = resolve_path(args.result)
    transfer_path = resolve_path(args.transfer)
    other_path = resolve_path(args.other)
    out_path = resolve_path(args.out)

    all_new_rows = []

    print("开始合并：")
    print(f"result 文件: {result_path}")
    print(f"transfer 文件: {transfer_path}")
    print(f"other 文件: {other_path}")
    print(f"输出文件: {out_path}")
    print(f"待处理 id 数量: {len(exp_ids)}")
    print("-" * 80)

    for exp_id in exp_ids:
        try:
            merged, counts, avg_info = build_eval_by_id(
                exp_id=exp_id,
                result_path=result_path,
                transfer_path=transfer_path,
                other_path=other_path,
                debug_avg=args.debug_avg,
            )
            all_new_rows.append(merged)

            print(f"id: {exp_id}")
            print(f"  result_LD.csv 命中行数: {counts['result_LD.csv']}")
            print(f"  transfer_LD.csv 命中行数: {counts['transfer_LD.csv']}")
            print(f"  other_metrics.csv 命中行数: {counts['other_metrics.csv']}")

            if pd.isna(avg_info["Avg"]):
                print("  Avg: 空")
            else:
                print(f"  Avg: {avg_info['Avg']:.4f}")

            if args.debug_avg:
                print(f"  Avg 参与平均模型数量: {len(avg_info['used_models'])}")
                print(f"  Avg 参与平均模型: {avg_info['used_models']}")
                print(f"  跳过白盒模型: {avg_info['skipped_whitebox']}")
                print(f"  空值跳过模型: {avg_info['skipped_empty']}")
                print(f"  缺失列跳过模型: {avg_info['skipped_missing']}")

        except Exception as exc:
            print(f"id: {exp_id}")
            print(f"  处理失败: {exc}")
        print("-" * 80)

    if not all_new_rows:
        raise RuntimeError("没有任何 id 成功合并，因此不会写入 eval.csv。")

    new_rows = pd.concat(all_new_rows, ignore_index=True)
    mode, before_rows, after_rows = upsert_rows_to_csv(new_rows, out_path)

    print("合并完成！")
    print(f"写入方式: {mode}")
    print(f"写入前行数: {before_rows}")
    print(f"写入后行数: {after_rows}")
    print(f"输出文件: {out_path}")

    # 每次从完整输出表重新计算，避免新追加的实验未同步到 TIS 结果。
    # TIS 仅写入单独的 *_with_tis.csv，不修改合并结果。
    run_compute_tis(input_csv=str(out_path), inplace=False)


if __name__ == "__main__":
    main()
