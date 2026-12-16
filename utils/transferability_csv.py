#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import ast
import csv
from typing import Dict, Any, List, Tuple, Optional

BASE_DIR = "/home/ubuntu/attack/AdvAD/attack_results"
DEFAULT_CSV_PATH = os.path.join(BASE_DIR, "transfer_LD.csv")

# 你指定的 10 个参数列顺序
LD_PARAM_FIELDS = [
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
]

# 固定的基础列顺序（动态模型列会追加在最后）
BASE_FIELD_ORDER = [
    "attack_id",
    "attack_method",
    "timestep_respacing",
    "model_name",
    "run_time",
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
    *LD_PARAM_FIELDS,
]

# 从 Namespace 里读的字段
NAMESPACE_KEYS = [
    "timestep_respacing",
    "noise_schedule",
    "classifier_scale",
    "use_ddim",
    "manual_seed",
    "eta",
    "batch_size",
    "budget_Xi",
    "attack_method",
    "attack_type",
    "image_size",
    "model_name",
    *LD_PARAM_FIELDS,
]

# 主 log 里要抓的指标
METRIC_PATTERNS = {
    "run_time": r"Run time:\s*([0-9.]+)",
    "avg_linf_0_255": r"Avg Linf\s*\(0-255\):\s*([0-9.]+)",
    "avg_linf_0_1": r"Avg Linf\s*\(0-1\):\s*([0-9.]+)",
    "avg_l2_0_255": r"Avg L2\s*\(0-255\):\s*([0-9.]+)",
    "avg_l2_0_1": r"Avg L2\s*\(0-1\):\s*([0-9.]+)",
    "avg_psnr": r"Avg PSNR:\s*([0-9.]+)",
    "avg_ssim": r"Avg SSIM:\s*([0-9.]+)",
    "avg_lpips": r"Avg LPIPS:\s*([0-9.]+)",
    "fid": r"FID:\s*([0-9.]+)",
}


def _safe_float(s: str) -> Optional[float]:
    try:
        return float(s)
    except Exception:
        return None


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def parse_namespace(text: str) -> Dict[str, Any]:
    m = re.search(r"Namespace\((.*?)\)\s*", text, flags=re.S)
    if not m:
        return {}

    inner = m.group(1).strip()
    dict_like = re.sub(r"(\b[a-zA-Z_]\w*)\s*=", r"'\1':", inner)
    dict_src = "{" + dict_like + "}"
    try:
        d = ast.literal_eval(dict_src)
        out: Dict[str, Any] = {}
        for k in NAMESPACE_KEYS:
            if k in d:
                out[k] = d[k]
        return out
    except Exception:
        return {}


def parse_metrics(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, pat in METRIC_PATTERNS.items():
        m = re.search(pat, text)
        if m:
            val = _safe_float(m.group(1))
            out[key] = val if val is not None else m.group(1)
    return out


def find_eval_dirs(attack_dir: str) -> List[str]:
    if not os.path.isdir(attack_dir):
        return []
    items: List[str] = []
    for name in os.listdir(attack_dir):
        full = os.path.join(attack_dir, name)
        if os.path.isdir(full) and name.startswith("eval_"):
            items.append(name)
    items.sort()
    return items


def parse_eval_log(eval_log_text: str) -> Dict[str, Any]:
    m_models = re.search(r"eval models:\s*(\[[^\]]*\])", eval_log_text)
    models: List[str] = []
    if m_models:
        try:
            models = ast.literal_eval(m_models.group(1))
        except Exception:
            models = []

    m_asr = re.search(r"untarget_asr:\s*([0-9.]+)", eval_log_text)
    asr_val = _safe_float(m_asr.group(1)) if m_asr else None

    out: Dict[str, Any] = {}
    if models and asr_val is not None:
        for model in models:
            out[str(model)] = asr_val
    return out


def load_csv(path: str) -> Tuple[List[str], List[Dict[str, str]]]:
    if not os.path.exists(path):
        return (["attack_id"], [])
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or ["attack_id"]
        rows = list(reader)
    if "attack_id" not in fieldnames:
        fieldnames = ["attack_id"] + [c for c in fieldnames if c != "attack_id"]
    return (fieldnames, rows)


def reorder_fieldnames(fieldnames: List[str]) -> List[str]:
    model_cols = [c for c in fieldnames if c not in BASE_FIELD_ORDER]
    model_cols.sort()
    ordered = [c for c in BASE_FIELD_ORDER if c in fieldnames]
    for c in model_cols:
        if c not in ordered:
            ordered.append(c)
    return ordered


def save_csv(path: str, fieldnames: List[str], rows: List[Dict[str, str]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ordered_fieldnames = reorder_fieldnames(fieldnames)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ordered_fieldnames)
        writer.writeheader()
        for r in rows:
            out_row = {k: r.get(k, "") for k in ordered_fieldnames}
            writer.writerow(out_row)


def upsert_row(
    fieldnames: List[str],
    rows: List[Dict[str, str]],
    new_row: Dict[str, Any],
) -> Tuple[List[str], List[Dict[str, str]]]:
    attack_id = str(new_row.get("attack_id", "")).strip()
    if not attack_id:
        raise ValueError("new_row missing attack_id")

    for k in new_row.keys():
        if k not in fieldnames:
            fieldnames.append(k)

    new_row_str = {k: ("" if v is None else str(v)) for k, v in new_row.items()}

    for r in rows:
        if str(r.get("attack_id", "")).strip() == attack_id:
            r.update(new_row_str)
            return reorder_fieldnames(fieldnames), rows

    rows.append(new_row_str)
    return reorder_fieldnames(fieldnames), rows


def parse_and_write(attack_id: str, csv_path: str = DEFAULT_CSV_PATH) -> None:
    attack_id = attack_id.strip()
    attack_dir = os.path.join(BASE_DIR, attack_id)
    attack_log = os.path.join(attack_dir, "log.txt")

    if not os.path.exists(attack_log):
        raise FileNotFoundError(f"Attack log not found: {attack_log}")

    text = read_text(attack_log)
    row: Dict[str, Any] = {"attack_id": attack_id}
    row.update(parse_namespace(text))
    row.update(parse_metrics(text))

    for ed in find_eval_dirs(attack_dir):
        elog_path = os.path.join(attack_dir, ed, "log.txt")
        if not os.path.exists(elog_path):
            continue
        row.update(parse_eval_log(read_text(elog_path)))

    fieldnames, rows = load_csv(csv_path)
    fieldnames, rows = upsert_row(fieldnames, rows, row)
    rows.sort(key=lambda r: r.get("attack_id", ""))
    save_csv(csv_path, fieldnames, rows)


if __name__ == "__main__":
    parse_and_write("attack20260305_131753")
