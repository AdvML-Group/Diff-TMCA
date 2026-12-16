# -*- coding: utf-8 -*-

"""
根据指定实验ID扫描已有log.txt

输出:
attack_results/eval.csv
attack_results/eval_with_tis.csv（在 eval.csv 写入后自动刷新）

功能:
1. 收集所有 key:value 数字指标
2. 收集所有模型 ASR
3. 不计算Avg
4. 不删除白盒
5. 列顺序：实验ID、transfer_asr_avg、模型ASR、不可察觉质量指标、其他字段
"""


import re
import pandas as pd
from pathlib import Path

from compute_tis_from_csv import run_compute_tis



# =====================================================
# 路径
# =====================================================

ROOT = Path("attack_results")

SAVE_PATH = ROOT / "eval.csv"



# =====================================================
# 指定实验ID
# =====================================================

USER_IDS = [

        "attack_resnet50_ddim1000",
        "attack_resnet50_ddim500",
        "attack_resnet50_ddim100",
        "attack_resnet50_ddim50",
        "attack_resnet50_ddim10",
        "attack_mobile_v2_ddim1000",
        "attack_mobile_v2_ddim500",
        "attack_mobile_v2_ddim100",
        "attack_mobile_v2_ddim50",
        "attack_mobile_v2_ddim10",
        "attack_vit_b_16_ddim1000",
        "attack_vit_b_16_ddim500",
        "attack_vit_b_16_ddim100",
        "attack_vit_b_16_ddim50",
        "attack_vit_b_16_ddim10",
        "attack_pit_b_ddim1000",
        "attack_pit_b_ddim500",
        "attack_pit_b_ddim100",
        "attack_pit_b_ddim50",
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

        "LD_Ens_mobile_v2_inception_v4_resnet18_ddim1000",
        "LD_Ens_mobile_v2_inception_v4_resnet18_ddim100",
        "LD_Ens_mobile_v2_inception_v4_resnet18_ddim10",
        "attack_Ens_mobile_v2_inception_v4_resnet18_ddim1000",
        "attack_Ens_mobile_v2_inception_v4_resnet18_ddim100",
        "attack_Ens_mobile_v2_inception_v4_resnet18_ddim10",


        "r-SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim1000",
        "r-SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim100",
        "r-SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
        "SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim1000",
        "SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim100",
        "SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
        "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim1000",
        "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim100",
        "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim10",


        "LD_Ens_SLIC_resnet50_mobile_v3_large_densenet121_ddim1000",
        "LD_Ens_SLIC_resnet50_mobile_v3_large_densenet121_ddim100",
        "LD_Ens_SLIC_resnet50_mobile_v3_large_densenet121_ddim10",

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

        "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim1000",
        "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim500",
        "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim100",
        "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim50",
        "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
        
        "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim1000",
        "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim500",
        "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim100",
        "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim50",
        "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim10",
        
        "Diff_TMCA_EM_resnet50_mobile_v3_large_densenet121_ddim1000",
        "Diff_TMCA_EM_resnet50_mobile_v3_large_densenet121_ddim500",
        "Diff_TMCA_EM_resnet50_mobile_v3_large_densenet121_ddim100",
        "Diff_TMCA_EM_resnet50_mobile_v3_large_densenet121_ddim50",
        "Diff_TMCA_EM_resnet50_mobile_v3_large_densenet121_ddim10",
        
        "Diff_TMCA_EM_mobile_v2_inception_v4_resnet18_ddim1000",
        "Diff_TMCA_EM_mobile_v2_inception_v4_resnet18_ddim500",
        "Diff_TMCA_EM_mobile_v2_inception_v4_resnet18_ddim100",
        "Diff_TMCA_EM_mobile_v2_inception_v4_resnet18_ddim50",
        "Diff_TMCA_EM_mobile_v2_inception_v4_resnet18_ddim10",
        
        "Sparse_Ens_vit_b_16_vit_t_vit_s_ddim1000",
        "Sparse_Ens_vit_b_16_vit_t_vit_s_ddim500",
        "Sparse_Ens_vit_b_16_vit_t_vit_s_ddim100",
        "Sparse_Ens_vit_b_16_vit_t_vit_s_ddim50",
        "Sparse_Ens_vit_b_16_vit_t_vit_s_ddim10",
        
        "Diff_TMCA_EM_vit_b_16_vit_t_vit_s_ddim1000",
        "Diff_TMCA_EM_vit_b_16_vit_t_vit_s_ddim500",
        "Diff_TMCA_EM_vit_b_16_vit_t_vit_s_ddim100",
        "Diff_TMCA_EM_vit_b_16_vit_t_vit_s_ddim50",
        "Diff_TMCA_EM_vit_b_16_vit_t_vit_s_ddim10",
        
        "Sparse_Ens_pit_b_pit_t_pit_s_ddim1000",
        "Sparse_Ens_pit_b_pit_t_pit_s_ddim500",
        "Sparse_Ens_pit_b_pit_t_pit_s_ddim100",
        "Sparse_Ens_pit_b_pit_t_pit_s_ddim50",
        "Sparse_Ens_pit_b_pit_t_pit_s_ddim10",


        "Diff_TMCA_EM_pit_b_pit_t_pit_s_ddim1000",
        "Diff_TMCA_EM_pit_b_pit_t_pit_s_ddim500",
        "Diff_TMCA_EM_pit_b_pit_t_pit_s_ddim100",
        "Diff_TMCA_EM_pit_b_pit_t_pit_s_ddim50",
        "Diff_TMCA_EM_pit_b_pit_t_pit_s_ddim10",
        
        
        "attack_vmamba_s_ddim1000",
        "attack_vmamba_s_ddim100",
        "attack_vmamba_s_ddim10",
        
        "Diff_TMCA_vmamba_s_ddim1000",
        "Diff_TMCA_vmamba_s_ddim100",
        "Diff_TMCA_vmamba_s_ddim10",
        
        "ssah_vim-small",
        "ssah_vmamba_s",
        "pgd_vim_small",
        "pgd_vmamba_s",
        "percal_vim-small",
        "percal_vmamba_s",
        "autoattack_vim-small",
        "autoattack_vmamba_s",
        "advdrop_vim-small",
        "advdrop_vmamba_s",
        
        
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



# =====================================================
# ASR模型
# =====================================================

ASR_MODELS = [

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

    "vmamba_s",

]



# =====================================================
# 指标名称转换
# =====================================================

RENAME = {

    "Avg Linf (0-255)":
    "avg_linf_0_255",

    "Avg Linf (0-1)":
    "avg_linf_0_1",


    "Avg L2 (0-255)":
    "avg_l2_0_255",

    "Avg L2 (0-1)":
    "avg_l2_0_1",


    "Avg L1 (0-255)":
    "avg_l1_0_255",

    "Avg L1 (0-1)":
    "avg_l1_0_1",


    "Avg PSNR":
    "avg_psnr",

    "Avg SSIM":
    "avg_ssim",

    "Avg MS-SSIM":
    "avg_ms_ssim",


    "Avg LPIPS":
    "avg_lpips",

    "Avg DISTS":
    "avg_dists",

    "Avg FSIM":
    "avg_fsim",


    "FID":
    "fid",

    "KID Mean":
    "kid_mean",

    "KID Std":
    "kid_std",

}



# =====================================================
# key:value匹配
# =====================================================

NUM_RE = re.compile(

    r"^\s*([^:]+?)\s*:\s*"

    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))"

)



def normalize_key(key):

    key = key.strip()

    key = re.sub(
        r"\s+",
        " ",
        key
    )

    return key




# =====================================================
# 解析单个log
# =====================================================


def parse_log(log_file):


    result={}


    text = log_file.read_text(
        encoding="utf-8",
        errors="ignore"
    )


    # =====================================
    # 1. 收集所有数字key:value
    # =====================================


    for line in text.splitlines():


        m = NUM_RE.match(line)


        if not m:
            continue


        key,value = m.groups()


        key = normalize_key(key)


        if key in RENAME:

            col = RENAME[key]

        else:

            col = key.replace(
                " ",
                "_"
            )


        try:

            result[col]=float(value)

        except:

            pass



    # =====================================
    # 2. 收集ASR
    # =====================================


    for model in ASR_MODELS:


        pattern = (

            rf"{re.escape(model)}"

            r"\s*\n"

            r".*?"

            r"untarget_asr:\s*([0-9.]+)"

        )


        m = re.search(
            pattern,
            text,
            re.S
        )


        if m:


            result[model]=float(
                m.group(1)
            )



    # =====================================
    # 3. 单个untarget_asr
    # =====================================


    m = re.search(

        r"untarget_asr:\s*([0-9.]+)",

        text

    )


    if m:

        result["untarget_asr"]=float(
            m.group(1)
        )


    return result




# =====================================================
# 收集一个ID
# =====================================================


def collect_id(exp_id):


    folder = ROOT / exp_id


    row={

        "attack_id":
        exp_id

    }


    if not folder.exists():

        print(
            "[Missing]",
            exp_id
        )

        return row



    logs=list(
        folder.rglob(
            "log.txt"
        )
    )


    print(
        exp_id,
        "logs:",
        len(logs)
    )



    for log in logs:


        values=parse_log(log)



        for k,v in values.items():


            # 多个log同一个指标
            # 保留第一次

            if k not in row:

                row[k]=v



    return row




# =====================================================
# 主函数
# =====================================================


def main():


    rows=[]


    for exp_id in USER_IDS:


        print(
            "Processing:",
            exp_id
        )


        rows.append(
            collect_id(exp_id)
        )



    df=pd.DataFrame(rows)

    # 固定输出列顺序，不受日志中指标出现顺序影响。
    id_cols = [col for col in ["attack_id"] if col in df.columns]
    avg_cols = [col for col in ["transfer_asr_avg"] if col in df.columns]
    model_cols = [model for model in ASR_MODELS if model in df.columns]
    quality_cols = [col for col in RENAME.values() if col in df.columns]
    ordered_cols = id_cols + avg_cols + model_cols + quality_cols
    other_cols = [col for col in df.columns if col not in ordered_cols]
    df = df[ordered_cols + other_cols]



    df.to_csv(

        SAVE_PATH,

        index=False,

        encoding="utf-8-sig"

    )


    print("==============================")
    print("Finished")
    print("Saved:")
    print(SAVE_PATH)

    print(
        "Columns:",
        len(df.columns)
    )

    print("==============================")


    # 使用本次生成的全部实验刷新 TIS；保留 eval.csv 原始内容。
    run_compute_tis(input_csv=str(SAVE_PATH), inplace=False)


if __name__=="__main__":

    main()
