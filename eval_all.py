from eval_asr_from_npz import eval_asr_from_npz
from eval_fid_from_npz import eval_fid_from_npz
from eval_quality_from_npz import eval_quality_from_npz
from eval_others_metrics_from_npz import eval_others_metrics_from_npz

def eval_all(file_name=None, re_logger=True, quant=False, model_name=None):
    eval_quality_from_npz(file_name=file_name, re_logger=re_logger, quant=quant)
    # eval_asr_from_npz(file_name=file_name, re_logger=re_logger, quant=quant, model_name=model_name)
    eval_fid_from_npz(file_name=file_name, re_logger=re_logger, quant=quant)
    eval_others_metrics_from_npz(file_name=file_name, re_logger=re_logger, quant=quant)

if __name__ == "__main__":
    dir_list = [
        # "attack_resnet50_ddim1000",
        # "attack_resnet50_ddim500",
        # "attack_resnet50_ddim100",
        # "attack_resnet50_ddim50",
        # "attack_resnet50_ddim10",
        # "attack_mobile_v2_ddim1000",
        # "attack_mobile_v2_ddim500",
        # "attack_mobile_v2_ddim100",
        # "attack_mobile_v2_ddim50",
        # "attack_mobile_v2_ddim10",
        # "attack_vit_b_16_ddim1000",
        # "attack_vit_b_16_ddim500",
        # "attack_vit_b_16_ddim100",
        # "attack_vit_b_16_ddim50",
        # "attack_vit_b_16_ddim10",
        # "attack_pit_b_ddim1000",
        # "attack_pit_b_ddim500",
        # "attack_pit_b_ddim100",
        # "attack_pit_b_ddim50",
        # "attack_pit_b_ddim10",
        # "attack20260509_111626",
        # "attack20260509_111628",
        # "attack20260425_213045",
        # "attack20260426_113116",
        # "attack_resnet50_lookahead_M=4",
        # "attack_resnet50_lookahead_M=5",
        # "RL_LD_vit_b_16_ddim1000",
        # "RL_LD_vit_b_16_ddim100",
        # "RL_LD_vit_b_16_ddim10",
        # "RL_LD_pit_b_ddim1000",
        # "RL_LD_pit_b_ddim100",
        # "RL_LD_pit_b_ddim10",
        # "attack_pit_b_ddim1000",
        # "attack_pit_b_ddim100",
        # "attack_pit_b_ddim10",
        # "attack_vit_b_16_ddim1000",
        # "attack_vit_b_16_ddim100",
        # "attack_vit_b_16_ddim10",
        # "RL_LD_resnet50_ddim1000",
        # "attack_resnet50",
        # "RL_LD_resnet50_ddim100",
        # "attack_resnet50_ddim100",
        # "RL_LD_resnet50_ddim10",
        # "attack_resnet50_ddim10",
        #
        # "RL_LD_mobile_v2_ddim1000",
        # "attack_mobile_v2",
        # "RL_LD_mobile_v2_ddim100",
        # "attack_mobile_v2_ddim100",
        # "RL_LD_mobile_v2_ddim10",
        # "attack_mobile_v2_ddim10",
        # "LD_Ens_mobile_v2_inception_v4_resnet18_ddim1000",
        # "LD_Ens_mobile_v2_inception_v4_resnet18_ddim100",
        # "LD_Ens_mobile_v2_inception_v4_resnet18_ddim10",
        # "attack_Ens_mobile_v2_inception_v4_resnet18_ddim1000",
        # "attack_Ens_mobile_v2_inception_v4_resnet18_ddim100",
        # "attack_Ens_mobile_v2_inception_v4_resnet18_ddim10",
        # "r-SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim1000",
        # "r-SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim100",
        # "r-SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
        # "SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim1000",
        # "SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim100",
        # "SVRG_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
        # "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim1000",
        # "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim100",
        # "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
        # "attack20260603_081640",
        # "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim1000",
        # "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim500",
        # "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim100",
        # "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim50",
        # "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
        # "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim1000",
        # "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim100",
        # "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim10",
        # "attack20260616_114714",

        # "LD_Ens_SLIC_resnet50_mobile_v3_large_densenet121_ddim1000",
        # "LD_Ens_SLIC_resnet50_mobile_v3_large_densenet121_ddim500",
        # "LD_Ens_SLIC_resnet50_mobile_v3_large_densenet121_ddim100",
        # "LD_Ens_SLIC_resnet50_mobile_v3_large_densenet121_ddim50",
        # "LD_Ens_SLIC_resnet50_mobile_v3_large_densenet121_ddim10",

        # "LD_Ens_SLIC_GradCAM_resnet50_mobile_v3_large_densenet121_ddim1000",
        # "LD_Ens_SLIC_GradCAM_resnet50_mobile_v3_large_densenet121_ddim500",
        # "LD_Ens_SLIC_GradCAM_resnet50_mobile_v3_large_densenet121_ddim100",
        # "LD_Ens_SLIC_GradCAM_resnet50_mobile_v3_large_densenet121_ddim50",
        # "LD_Ens_SLIC_GradCAM_resnet50_mobile_v3_large_densenet121_ddim10",

        # "LD_DCR_resnet50_ddim1000",
        # "LD_DCR_resnet50_ddim100",
        # "LD_DCR_resnet50_ddim10",

        # "LD_DCR_mobile_v2_ddim1000",
        # "LD_DCR_mobile_v2_ddim100",
        # "LD_DCR_mobile_v2_ddim10",

        # "attack20260623_164912",
        # "attack20260624_080904",

        # "Sparse_Ens_LD_resnet50_mobile_v3_large_densenet121_ddim1000",
        # "Sparse_Ens_LD_resnet50_mobile_v3_large_densenet121_ddim100",
        # "Sparse_Ens_LD_resnet50_mobile_v3_large_densenet121_ddim10",

        # "Sparse_Ens_LD_mobile_v2_inception_v4_resnet18_ddim1000",
        # "Sparse_Ens_LD_mobile_v2_inception_v4_resnet18_ddim100",
        # "Sparse_Ens_LD_mobile_v2_inception_v4_resnet18_ddim10",



        # "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim100",
        # "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
        # "Sparse_Ens_LD_mobile_v2_inception_v4_resnet18_ddim1000",

        # "Pixel_resnet50_ddim10",
        # "Block_resnet50_ddim10",
        # "Joint_resnet50_ddim10",
        # "Slic_resnet50_ddim10",
        # "Slic_single_resnet50_ddim10",

        # "attack20260729_095323",  # pixel
        # "attack20260729_101201",  # block
        # "attack20260730_080430",  # slic_single

        # "attack20260730_154810",  # sparse_ens_ddim500
        # "attack20260730_102510",  # slic_GradCAM_ddim500
        # "attack20260907_112859",
        
        # "Pixel_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
        # "Block_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
        # "Joint_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
        # "Slic_single_Ens_resnet50_mobile_v3_large_densenet121_ddim10",
        
        # "Diff_TMCA_resnet50_ddim1000",
        # "Diff_TMCA_resnet50_ddim100",
        # "Diff_TMCA_resnet50_ddim10",
        # "Diff_TMCA_mobile_v2_ddim1000",
        # "Diff_TMCA_mobile_v2_ddim100",
        # "Diff_TMCA_mobile_v2_ddim10",
        
        # "Diff_TMCA_vit_b_16_ddim1000",
        # "Diff_TMCA_vit_b_16_ddim100",
        # "Diff_TMCA_vit_b_16_ddim10",
        # "Diff_TMCA_pit_b_ddim1000",
        # "Diff_TMCA_pit_b_ddim100",
        # "Diff_TMCA_pit_b_ddim10",
        
        # "LD_vit_b_16_ddim1000",
        # "attack_vit_b_16_ddim1000",
        
        # "advad_Multi-view_resnet50_ddim10",
        # "advad_Temporal-Smoothing_resnet50_ddim10",
        
        # "attack_vim-small_ddim1000",
        # "attack_vim-small_ddim100",
        # "attack_vim-small_ddim10",
        # "Diff_TMCA_vim-small_ddim1000",
        # "Diff_TMCA_vim-small_ddim100",
        # "Diff_TMCA_vim-small_ddim10",
        
        # "lambda_0.5_resnet50_ddim10",
        # "lambda_0.4_resnet50_ddim10",
        # "lambda_0.3_resnet50_ddim10",
        # "lambda_0.2_resnet50_ddim10",
        # "lambda_0.1_resnet50_ddim10",
        # "lambda_0_resnet50_ddim10",
        
        # "M_8_resnet50_ddim10",
        # "M_6_resnet50_ddim10",
        # "M_4_resnet50_ddim10",
        # "M_2_resnet50_ddim10",
        # "M_1_resnet50_ddim10",
        
        # "beta_0.30_resnet50_ddim10",
        # "beta_0.25_resnet50_ddim10",
        # "beta_0.20_resnet50_ddim10",
        # "beta_0.15_resnet50_ddim10",
        # "beta_0.10_resnet50_ddim10",
        # "beta_0.05_resnet50_ddim10",
        # "beta_0_resnet50_ddim10",
        
        # "alpha_0.9_resnet50_ddim10",
        # "alpha_0.7_resnet50_ddim10",
        # "alpha_0.5_resnet50_ddim10",
        # "alpha_0.3_resnet50_ddim10",
        # "alpha_0.1_resnet50_ddim10",
        
        # "k_10_resnet50_ddim10",
        # "k_9_resnet50_ddim10",
        # "k_8_resnet50_ddim10",
        # "k_7_resnet50_ddim10",
        # "k_6_resnet50_ddim10",
        # "k_5_resnet50_ddim10",
        # "k_4_resnet50_ddim10",
        # "k_3_resnet50_ddim10",
        # "k_2_resnet50_ddim10",
        # "k_1_resnet50_ddim10",
        
        
        # "Diff_TMCA_EM_resnet50_mobile_v3_large_densenet121_ddim1000",
        # "Diff_TMCA_EM_resnet50_mobile_v3_large_densenet121_ddim500",
        # "Diff_TMCA_EM_resnet50_mobile_v3_large_densenet121_ddim100",
        # "Diff_TMCA_EM_resnet50_mobile_v3_large_densenet121_ddim50",
        # "Diff_TMCA_EM_resnet50_mobile_v3_large_densenet121_ddim10",
        
        # "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim1000",
        # "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim500",
        # "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim100",
        # "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim50",
        # "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim10",
        
        # "Diff_TMCA_EM_mobile_v2_inception_v4_resnet18_ddim1000",
        # "Diff_TMCA_EM_mobile_v2_inception_v4_resnet18_ddim500",
        # "Diff_TMCA_EM_mobile_v2_inception_v4_resnet18_ddim100",
        # "Diff_TMCA_EM_mobile_v2_inception_v4_resnet18_ddim50",
        # "Diff_TMCA_EM_mobile_v2_inception_v4_resnet18_ddim10",
        
        # "Sparse_Ens_vit_b_16_vit_t_vit_s_ddim1000",
        # "Sparse_Ens_vit_b_16_vit_t_vit_s_ddim500",
        # "Sparse_Ens_vit_b_16_vit_t_vit_s_ddim100",
        # "Sparse_Ens_vit_b_16_vit_t_vit_s_ddim50",
        # "Sparse_Ens_vit_b_16_vit_t_vit_s_ddim10",
        
        # "Diff_TMCA_EM_vit_b_16_vit_t_vit_s_ddim1000",
        # "Diff_TMCA_EM_vit_b_16_vit_t_vit_s_ddim500",
        # "Diff_TMCA_EM_vit_b_16_vit_t_vit_s_ddim100",
        # "Diff_TMCA_EM_vit_b_16_vit_t_vit_s_ddim50",
        # "Diff_TMCA_EM_vit_b_16_vit_t_vit_s_ddim10",
        

        # "Sparse_Ens_pit_b_pit_t_pit_s_ddim1000",
        # "Sparse_Ens_pit_b_pit_t_pit_s_ddim500",
        # "Sparse_Ens_pit_b_pit_t_pit_s_ddim100",
        # "Sparse_Ens_pit_b_pit_t_pit_s_ddim500",
        # "Sparse_Ens_pit_b_pit_t_pit_s_ddim10",


        # "Diff_TMCA_EM_pit_b_pit_t_pit_s_ddim1000",
        # "Diff_TMCA_EM_pit_b_pit_t_pit_s_ddim500",
        # "Diff_TMCA_EM_pit_b_pit_t_pit_s_ddim100",
        # "Diff_TMCA_EM_pit_b_pit_t_pit_s_ddim50",
        # "Diff_TMCA_EM_pit_b_pit_t_pit_s_ddim10",



        # "attack_vmamba_s_ddim1000",
        # "attack_vmamba_s_ddim100",
        # "attack_vmamba_s_ddim10",
        
        # "Diff_TMCA_vmamba_s_ddim1000",
        # "Diff_TMCA_vmamba_s_ddim100",
        # "Diff_TMCA_vmamba_s_ddim10",
        
        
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
        
        # "ssah_resnet50",
        # "ssah_mobile_v2",
        # "ssah_vit_b",
        # "ssah_pit_b",
        
        # "advdrop_resnet50",
        # "advdrop_mobile_v2",
        # "advdrop_vit_b",
        # "advdrop_pit_b",
        
        # "percal_resnet50",
        # "percal_mobile_v2",
        # "percal_vit_b",
        # "percal_pit_b",
        
        # "pgd_resnet50",
        # "pgd_mobile_v2",
        # "pgd_vit_b",
        # "pgd_pit_b",
        
        # "autoattack_resnet50",
        # "autoattack_mobile_v2",
        # "autoattack_vit_b",
        # "autoattack_pit_b",
        # "attack20261009_130918",
        # "attack20261009_130923",
        # "attack20261014_160812",
        
    ]
    for dir in dir_list:
        print("*********************** Eval All {} ***********************".format(dir))

        '''Eval normal quanted (8-bit image) results for AdvAD (quant=True)'''
        eval_all(file_name=dir, re_logger=True, quant=True, model_name="resnet50")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="resnet18")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="resnet34")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="resnet101")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="resnet152")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="swin")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="vim-small")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="mobile_v2")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="vgg19")

        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="inception_v3")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="vgg11")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="densenet201")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="inception_resnet_v2")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="googlenet")

        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="vgg13")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="vgg16")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="vit_b_16")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="pit_b")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="cait_s24")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="visformer")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="levit")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="deit_base")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="convit_base")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="swin")

        print("************************ Done ************************")

