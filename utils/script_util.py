import argparse
import inspect

# from . import attack_gaussian_diffusion_eps as gd
from .respace import (
    SpacedDiffusion_AdvAD,
    SpacedDiffusion_AdvAD_X,
    SpacedDiffusion_AdvAD_Lookahead,
    SpacedDiffusion_AdvAD_Finall,
    SpacedDiffusion_AdvAD_SLIC,
    SpacedDiffusion_AdvAD_Lookahead_DI,
    SpacedDiffusion_AdvAD_RL_LD,
    SpacedDiffusion_AdvAD_RLinT_LD,
    SpacedDiffusion_AdvAD_Sparse_Ens,
    SpacedDiffusion_AdvAD_Lookahead_DI_SLIC,
    SpacedDiffusion_AdvAD_LD_Sparse,
    SpacedDiffusion_AdvAD_Sparse_Ens_LD,
    SpacedDiffusion_AdvAD_LD_DCR_Mask,
    SpacedDiffusion_AdvAD_Lookahead_DI_Ens_SLIC_InGrad,
    SpacedDiffusion_Diff_TMCA,
    SpacedDiffusion_Diff_TMCA_EM,
    space_timesteps,
)

NUM_CLASSES = 1000


def diffusion_defaults():
    """
    Defaults for image and classifier training.
    """
    return dict(
        learn_sigma=False,
        diffusion_steps=1000,
        noise_schedule="linear",
        timestep_respacing="",
        use_kl=False,
        predict_xstart=False,
        rescale_timesteps=False,
        rescale_learned_sigmas=False,
    )


def model_and_diffusion_defaults():
    """
    Defaults for image training.
    """
    res = dict(
        image_size=64,
        num_channels=128,
        num_res_blocks=2,
        num_heads=4,
        num_heads_upsample=-1,
        num_head_channels=-1,
        attention_resolutions="16,8",
        channel_mult="",
        dropout=0.0,
        class_cond=False,
        use_checkpoint=False,
        use_scale_shift_norm=True,
        resblock_updown=False,
        use_fp16=False,
        use_new_attention_order=False,
    )
    res.update(diffusion_defaults())
    return res



def create_diffusion(
    image_size,
    class_cond,
    learn_sigma,
    num_channels,
    num_res_blocks,
    channel_mult,
    num_heads,
    num_head_channels,
    num_heads_upsample,
    attention_resolutions,
    dropout,
    diffusion_steps,
    noise_schedule,
    timestep_respacing,
    use_kl,
    predict_xstart,
    rescale_timesteps,
    rescale_learned_sigmas,
    use_checkpoint,
    use_scale_shift_norm,
    resblock_updown,
    use_fp16,
    use_new_attention_order,
    attack_method,
):
    diffusion = create_gaussian_diffusion(
        attack_method=attack_method,
        steps=diffusion_steps,
        learn_sigma=learn_sigma,
        noise_schedule=noise_schedule,
        use_kl=use_kl,
        predict_xstart=predict_xstart,
        rescale_timesteps=rescale_timesteps,
        rescale_learned_sigmas=rescale_learned_sigmas,
        timestep_respacing=timestep_respacing,
    )
    return diffusion


def create_gaussian_diffusion(
    *,
    attack_method=None,
    steps=1000,
    learn_sigma=False,
    sigma_small=False,
    noise_schedule="linear",
    use_kl=False,
    predict_xstart=False,
    rescale_timesteps=False,
    rescale_learned_sigmas=False,
    timestep_respacing="",
):
    assert attack_method is not None

    if attack_method=="AdvAD":
        from attacks import AdvAD as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD
    elif attack_method=="AdvAD-X":
        from attacks import AdvAD_X as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_X
    elif attack_method=="AdvAD-Lookahead":
        from attacks import AdvAD_lookahead as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Lookahead
    elif attack_method=="AdvAD-Finall":
        from attacks import AdvAD_finall as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Finall
    elif attack_method=="AdvAD-SLIC":
        from attacks import AdvAD_SLIC as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_SLIC
    elif attack_method=="AdvAD-Lookahead-DI":
        from attacks import AdvAD_Lookahead_DI as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Lookahead_DI
    elif attack_method=="AdvAD-RL-LD":
        from attacks import AdvAD_RL_LD as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_RL_LD
    elif attack_method=="AdvAD-RLinT-LD":
        from attacks import AdvAD_RLinT_LD as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_RLinT_LD
    elif attack_method=="AdvAD-RLinT-LD-Ensemble":
        from attacks import AdvAD_RLinT_LD as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_RLinT_LD
    elif attack_method=="AdvAD-LD":
        from attacks import AdvAD_Lookahead_DI as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Lookahead_DI
    elif attack_method=="AdvAD-LD-Ens":
        from attacks import AdvAD_Lookahead_DI as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Lookahead_DI
    elif attack_method=="AdvAD-Ens":
        from attacks import AdvAD as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD
    elif attack_method=="AdvAD-Sparse-Ens":
        from attacks import AdvAD_Sparse_Ens as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Sparse_Ens
    elif attack_method=="AdvAD-SVRG":
        from attacks import AdvAD_Sparse_Ens as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Sparse_Ens
    elif attack_method=="AdvAD-r-SVRG":
        from attacks import AdvAD_Sparse_Ens as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Sparse_Ens
    elif attack_method=="AdvAD-LD-Ens-SLIC":
        from attacks import AdvAD_Lookahead_DI_SLIC as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Lookahead_DI_SLIC
    elif attack_method=="AdvAD-LD-Ens-GradCAM":
        from attacks import AdvAD_Lookahead_DI_SLIC as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Lookahead_DI_SLIC
    elif attack_method=="AdvAD-LD-Sparse":
        from attacks import AdvAD_Lookahead_DI_Sparse as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_LD_Sparse
    elif attack_method=="AdvAD-LD-DCR":
        from attacks import AdvAD_Lookahead_DI as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Lookahead_DI
    elif attack_method=="AdvAD-Sparse-Ens-LD":
        from attacks import AdvAD_Sparse_Ens_LD as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Sparse_Ens_LD
    elif attack_method=="AdvAD-LD-DCR-Mask-pixel":
        from attacks import AdvAD_LD_DCR_Mask as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_LD_DCR_Mask
    elif attack_method=="AdvAD-LD-DCR-Mask-block":
        from attacks import AdvAD_LD_DCR_Mask as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_LD_DCR_Mask
    elif attack_method=="AdvAD-LD-DCR-Mask-joint":
        from attacks import AdvAD_LD_DCR_Mask as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_LD_DCR_Mask
    elif attack_method=="AdvAD-LD-DCR-Mask-none":
        from attacks import AdvAD_LD_DCR_Mask as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_LD_DCR_Mask
    elif attack_method=="AdvAD-LD-Ens-Mask-none":
        from attacks import AdvAD_LD_DCR_Mask as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_LD_DCR_Mask
    elif attack_method=="AdvAD-LD-DCR-Ens-SLIC":
        from attacks import AdvAD_Lookahead_DI_SLIC as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Lookahead_DI_SLIC
    elif attack_method=="AdvAD-LD-DCR-SLIC":
        from attacks import AdvAD_Lookahead_DI_SLIC as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Lookahead_DI_SLIC
    elif attack_method=="AdvAD-LD-DCR-Ens-SLIC-GradCAM":
        from attacks import AdvAD_Lookahead_DI_SLIC as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Lookahead_DI_SLIC
    elif attack_method=="AdvAD-LD-DCR-SLIC-GradCAM":
        from attacks import AdvAD_Lookahead_DI_SLIC as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Lookahead_DI_SLIC
    elif attack_method == "AdvAD-LD-Ens-SLIC-GradCAM":
        from attacks import AdvAD_Lookahead_DI_SLIC as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Lookahead_DI_SLIC
    elif attack_method=="AdvAD-LD-Ens-SLIC-InGrad":
        from attacks import AdvAD_Lookahead_DI_Ens_SLIC_InGrad as gd
        SpacedDiffusion = SpacedDiffusion_AdvAD_Lookahead_DI_Ens_SLIC_InGrad
    elif attack_method=="Diff-TMCA":
        from attacks import Diff_TMCA as gd
        SpacedDiffusion = SpacedDiffusion_Diff_TMCA
    elif attack_method=="Diff-TMCA-EM":
        from attacks import Diff_TMCA_EM as gd
        SpacedDiffusion = SpacedDiffusion_Diff_TMCA_EM

    betas = gd.get_named_beta_schedule(noise_schedule, steps)
    if use_kl:
        loss_type = gd.LossType.RESCALED_KL
    elif rescale_learned_sigmas:
        loss_type = gd.LossType.RESCALED_MSE
    else:
        loss_type = gd.LossType.MSE
    if not timestep_respacing:
        timestep_respacing = [steps]
    return SpacedDiffusion(
        use_timesteps=space_timesteps(steps, timestep_respacing),
        betas=betas,
        model_mean_type=(
            gd.ModelMeanType.EPSILON if not predict_xstart else gd.ModelMeanType.START_X
        ),
        model_var_type=(
            (
                gd.ModelVarType.FIXED_LARGE
                if not sigma_small
                else gd.ModelVarType.FIXED_SMALL
            )
            if not learn_sigma
            else gd.ModelVarType.LEARNED_RANGE
        ),
        loss_type=loss_type,
        rescale_timesteps=rescale_timesteps,
    )



def add_dict_to_argparser(parser, default_dict):
    for k, v in default_dict.items():
        v_type = type(v)
        if v is None:
            v_type = str
        elif isinstance(v, bool):
            v_type = str2bool
        parser.add_argument(f"--{k}", default=v, type=v_type)


def args_to_dict(args, keys):
    return {k: getattr(args, k) for k in keys}


def str2bool(v):
    """
    https://stackoverflow.com/questions/15008758/parsing-boolean-values-with-argparse
    """
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("boolean value expected")
