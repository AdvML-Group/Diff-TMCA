from eval_asr_from_npz import eval_asr_from_npz
from eval_fid_from_npz import eval_fid_from_npz
from eval_quality_from_npz import eval_quality_from_npz
from utils.transferability_csv import parse_and_write

def eval_all(file_name=None, re_logger=True, quant=False, model_name=None):
    eval_asr_from_npz(file_name=file_name, re_logger=re_logger, quant=quant, model_name=model_name)

if __name__ == "__main__":
    dir_list = [
        # "attack_resnet50_lookahead_M=3",
        # "attack_resnet50_lookahead_M=4",
        # "attack_resnet50_lookahead_M=5",
        # "RL_LD_vit_b_16_ddim1000",
        # "attack_vit_b_16_ddim1000",
        # "RL_LD_pit_b_ddim1000",

        # "attack20260625_103957",
        # "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim1000",
        # "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim100",
        # "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim10",

        # "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim1000",
        # "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim100",
        # "Sparse_Ens_mobile_v2_inception_v4_resnet18_ddim10",

        # "Sparse_Ens_LD_mobile_v2_inception_v4_resnet18_ddim1000",
        # "Pixel_resnet50_ddim10",
        # "Block_resnet50_ddim10",
        # "Joint_resnet50_ddim10",
        # "Slic_resnet50_ddim10",
        # "Slic_single_resnet50_ddim10",

        # "attack20260729_095323",  # pixel
        # "attack20260729_101201",  # block
        # "attack20260729_100523",  # slic_single
        # "attack20260729_095323",  # slic_ddim50

        # "Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim1000",
        # "attack20260730_154810", # Sparse_Ens_resnet50_mobile_v3_large_densenet121_ddim500
        # "attack20260730_080103",  # LD_Ens_SLIC_GradCAM_resnet50_mobile_v3_large_densenet121_ddim10
        # "attack20260730_093322",  # LD_Ens_SLIC_GradCAM_resnet50_mobile_v3_large_densenet121_ddim50
        # "attack20260730_091948",  # LD_Ens_SLIC_GradCAM_resnet50_mobile_v3_large_densenet121_ddim100
        # "attack20260730_102510",  # LD_Ens_SLIC_GradCAM_resnet50_mobile_v3_large_densenet121_ddim500
        # "attack20260730_162852",  # LD_Ens_SLIC_GradCAM_resnet50_mobile_v3_large_densenet121_ddim1000
        # "attack20260730_164532",  # 3
        # "attack20260730_162826",  # 1

        # "attack20260829_065644", # vit_b_16_ddim10
        # "attack20260829_064537", # pit_ddim10

        # "attack_resnet50_ddim10",
        # "attack20260907_040548", # mask_pixel  50  0.6
        # "attack20260907_093014", # block_pixel  50  0.6
        # "attack20260907_112859", # joint_pixel  20.0  10  0.6
        # "attack20260904_060333", # slic_gradcam
        
        # "LD_resnet50_ddim100",
        # "attack_resnet50_ddim100",
        # "attack_resnet50_ddim1000",
        # "LD_vit_b_16_ddim1000",
        # "attack_vit_b_16_ddim1000"
        # "attack20260917_034708",
        
        # "Diff_TMCA_vit_b_16_ddim1000",
        # "Diff_TMCA_pit_b_ddim1000",
        
        # "attack_vim-small_ddim1000",
        # "pgd_resnet50",
        # "pgd_pit_b",

        # "attack20261009_034329",
        # "attack20261009_034218",
        # "attack20261009_062556",
        # "attack20261009_062601",
        # "attack20261009_062610",
        # "attack20261009_092228",
        # "attack20261009_092234",
        # "attack20261009_092240",
        # "attack20261009_130918",
        # "attack20261009_130923",
        # "attack20261009_130931",
        # "attack20261011_053521",
        # "attack20261010_132955",
        # "attack20261010_133014",
        # "attack_resnet50_ddim500",
        # "attack20261013_075225", #triad-vit-ddim10
        # "attack20261013_080033", #our-vit-ddim10
        # "attack20261013_085210", #triad-vit-ddim100
        # "attack20261013_104213", #our-vit-ddim100
        # "attack20261014_035837", #triad-vit-ddim500
        # "attack20261014_040106" #our-vit-ddim500
        
        # "attack_vmamba_s_ddim10",
        # "Diff_TMCA_EM_vit_b_16_vit_t_vit_s_ddim100",
        # "attack20261014_090329",
        # "attack20261015_133832", #ours-vit-ddim500-1
        # "attack20261015_161941", #ours-vit-ddim500-2

        # "attack20261016_023516", #triad-vit-ddim1000
        # "attack20261016_024010", #ours-vit-ddim1000
        # "attack20261016_072701", #advad-vit-ddim500
        # "attack20261017_150223",
        # "attack20261018_081215",
        # "attack20261018_112852",
        # "attack20261018_152154",
        # "attack20261018_154908",
        "attack20261018_163011",
        
    ]
    for dir in dir_list:
        print("*********************** Eval All {} ***********************".format(dir))

        '''Eval normal quanted (8-bit image) results for AdvAD (quant=True)'''
        # CNN
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="resnet50")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="mobile_v2")
        eval_all(file_name=dir, re_logger=True, quant=True, model_name="inception_v3")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="vgg19")
        
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="vgg11")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="densenet121")
        eval_all(file_name=dir, re_logger=True, quant=True, model_name="densenet201")
        eval_all(file_name=dir, re_logger=True, quant=True, model_name="inception_resnet_v2")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="googlenet")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="convnext_tiny")
        

        # ViT
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="vit_b_16")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="pit_b")

        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="cait_s24")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="levit")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="deit_base")
        eval_all(file_name=dir, re_logger=True, quant=True, model_name="deit_small")
        eval_all(file_name=dir, re_logger=True, quant=True, model_name="visformer")
        
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="convit_base")
        eval_all(file_name=dir, re_logger=True, quant=True, model_name="swin")
        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="vmamba_s")


        # eval_all(file_name=dir, re_logger=True, quant=True, model_name="vim-small")

        parse_and_write(dir)

        '''Eval raw floating-point data w/o quant for AdvAD-X (quant=False)'''
        # eval_all(file_name=dir, re_logger=True, quant=False, model_name="resnet50")

        print("************************ Done ************************")
