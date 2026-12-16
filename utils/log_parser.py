from __future__ import annotations

import csv
import re
import ast
from pathlib import Path
from typing import Any, Dict, List, Set

# ====== 路径：以当前文件为锚点 ======
_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parent.parent
ATTACK_RESULTS_DIR = _PROJECT_ROOT / "attack_results"
DEFAULT_CSV_PATH = ATTACK_RESULTS_DIR / "result_LD.csv"

# ---------- regex ----------
_NAMESPACE_RE = re.compile(r"^\s*Namespace\((.*)\)\s*$")
_RUNTIME_RE = re.compile(r"\bRun\s*time\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
_METRIC_RE = re.compile(r"^\s*(?P<key>[^:]+?)\s*:\s*(?P<val>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*$")
_EVAL_MODELS_RE = re.compile(r"\beval\s*models\s*:\s*(\[[^\]]*\])")
_UNTARGET_ASR_RE = re.compile(r"\buntarget_asr\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")

# 你指定的 10 个参数列顺序
LD_PARAM_FIELDS: List[str] = [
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

# 结果 CSV 的固定列顺序
DEFAULT_FIELDNAMES: List[str] = [
    "attack_id",
    "attack_method",
    "timestep_respacing",
    "model_name",
    "runtime_sec",
    "untarget_asr",
    "avg_linf_0_255",
    "avg_l2_0_255",
    "avg_linf_0_1",
    "avg_l2_0_1",
    "avg_psnr",
    "avg_ssim",
    "avg_lpips",
    "fid",
    "eval_models",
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

# Namespace 里要抓的 key
NAMESPACE_KEYS: List[str] = [
    "attack_method",
    "timestep_respacing",
    "model_name",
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


def _safe_float(x: str) -> Any:
    try:
        return float(x)
    except Exception:
        return ""


def _canon_key(key: str) -> str:
    return re.sub(r"\s+", " ", key.strip())


def _empty_row(attack_id: str, fieldnames: List[str]) -> Dict[str, Any]:
    row = {k: "" for k in fieldnames}
    row["attack_id"] = attack_id
    return row


def _parse_namespace_inner_to_dict(inner: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    pairs: List[str] = []
    buf: List[str] = []
    depth, in_str, quote = 0, False, ""

    for ch in inner:
        if in_str:
            buf.append(ch)
            if ch == quote:
                in_str = False
            continue

        if ch in ("'", '"'):
            in_str, quote = True, ch
            buf.append(ch)
            continue

        if ch in "([{":
            depth += 1
            buf.append(ch)
            continue

        if ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
            continue

        if ch == "," and depth == 0:
            seg = "".join(buf).strip()
            if seg:
                pairs.append(seg)
            buf = []
        else:
            buf.append(ch)

    seg = "".join(buf).strip()
    if seg:
        pairs.append(seg)

    for p in pairs:
        if "=" not in p:
            continue
        k, v = p.split("=", 1)
        k, v = k.strip(), v.strip()
        try:
            out[k] = ast.literal_eval(v)
        except Exception:
            out[k] = v
    return out


def parse_attack_log_to_row(attack_id: str, attack_results_dir: Path = ATTACK_RESULTS_DIR) -> Dict[str, Any]:
    row = _empty_row(attack_id, DEFAULT_FIELDNAMES)
    log_path = attack_results_dir / attack_id / "log.txt"
    if not log_path.is_file():
        return row

    try:
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue

                m = _NAMESPACE_RE.match(s)
                if m:
                    d = _parse_namespace_inner_to_dict(m.group(1))
                    for k in NAMESPACE_KEYS:
                        if k in d:
                            row[k] = d[k]
                    continue

                m = _RUNTIME_RE.search(s)
                if m:
                    row["runtime_sec"] = _safe_float(m.group(1))
                    continue

                m = _EVAL_MODELS_RE.search(s)
                if m:
                    row["eval_models"] = m.group(1).strip()
                    continue

                m = _UNTARGET_ASR_RE.search(s)
                if m:
                    row["untarget_asr"] = _safe_float(m.group(1))
                    continue

                m = _METRIC_RE.match(s)
                if not m:
                    continue

                key = _canon_key(m.group("key"))
                val = _safe_float(m.group("val"))

                if key == "Avg Linf (0-255)":
                    row["avg_linf_0_255"] = val
                elif key == "Avg Linf (0-1)":
                    row["avg_linf_0_1"] = val
                elif key == "Avg L2 (0-255)":
                    row["avg_l2_0_255"] = val
                elif key == "Avg L2 (0-1)":
                    row["avg_l2_0_1"] = val
                elif key == "Avg PSNR":
                    row["avg_psnr"] = val
                elif key == "Avg SSIM":
                    row["avg_ssim"] = val
                elif key == "Avg LPIPS":
                    row["avg_lpips"] = val
                elif key == "FID":
                    row["fid"] = val
    except Exception:
        return row

    return row


def _load_existing_rows(csv_path: Path) -> List[Dict[str, Any]]:
    if not csv_path.is_file():
        return []
    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            r = csv.DictReader(f)
            return list(r)
    except Exception:
        return []


def write_or_update_row(row: Dict[str, Any], csv_path: Path = DEFAULT_CSV_PATH, skip_if_exists: bool = True) -> bool:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = _load_existing_rows(csv_path)

    attack_id = str(row.get("attack_id", "")).strip()
    if not attack_id:
        return False

    found = False
    for old in rows:
        if str(old.get("attack_id", "")).strip() == attack_id:
            if skip_if_exists:
                return False
            for k in DEFAULT_FIELDNAMES:
                old[k] = row.get(k, old.get(k, ""))
            found = True
            break

    if not found:
        rows.append({k: row.get(k, "") for k in DEFAULT_FIELDNAMES})

    # 所有旧行也按新表头补齐，并固定顺序写回
    normalized_rows: List[Dict[str, Any]] = []
    for r in rows:
        normalized_rows.append({k: r.get(k, "") for k in DEFAULT_FIELDNAMES})

    normalized_rows.sort(key=lambda x: str(x.get("attack_id", "")))

    try:
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=DEFAULT_FIELDNAMES)
            w.writeheader()
            for r in normalized_rows:
                w.writerow(r)
        return True
    except Exception:
        return False


def export_attack_to_results_csv(
    attack_id: str,
    attack_results_dir: Path = ATTACK_RESULTS_DIR,
    csv_path: Path = DEFAULT_CSV_PATH,
    skip_if_exists: bool = True,
) -> Dict[str, Any]:
    row = parse_attack_log_to_row(attack_id=attack_id, attack_results_dir=attack_results_dir)
    write_or_update_row(row=row, csv_path=csv_path, skip_if_exists=skip_if_exists)
    return row


if __name__ == "__main__":
    test_attack_id = "attack20260304_154601"
    row = export_attack_to_results_csv(test_attack_id)
    print("Parsed row (non-empty):")
    for k in DEFAULT_FIELDNAMES:
        v = row.get(k, "")
        if v != "":
            print(f"{k}: {v}")
    print(f"\nCSV saved to: {DEFAULT_CSV_PATH}")
