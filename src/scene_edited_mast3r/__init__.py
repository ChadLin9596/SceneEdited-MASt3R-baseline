import os
import sys

_dir = os.path.abspath(os.path.dirname(__file__))
sys.path.append(os.path.join(_dir, "mast3r"))

import numpy as np
import shutil
import tempfile
import gc
import torch
import cv2
import numpy as np

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import mast3r.utils.path_to_dust3r  # noqa
import dust3r.utils.path_to_croco  # noqa

# from mast3r.demo import get_args_parser, main_demo
from dust3r.utils.device import to_numpy
from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
from mast3r.model import AsymmetricMASt3R

from dust3r.image_pairs import make_pairs
from dust3r.utils.image import load_images

torch.backends.cuda.matmul.allow_tf32 = True

_model = None


def _get_model(device="cuda"):

    global _model

    if _model is not None:
        return _model

    path = os.path.join(_dir, "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth")

    _model = AsymmetricMASt3R.from_pretrained(path).to(device)
    _model.eval()
    return _model


def _clear_model():

    global _model
    if _model is not None:
        del _model
        _model = None
        gc.collect()
        torch.cuda.empty_cache()


def get_reconstruction_from_image_files(
    files,
    image_size=512,
    verbose=False,
    device="cuda",
    scene_graph="complete",
    prefilter=None,
    symmetrize=True,
    learning_rate_global_align=0.07,
    learning_rate_refinement=0.014,
    num_iter_global_align=500,
    num_iter_refinement=200,
    opt_depth=True,
    shared_intrinsics=False,
    matching_conf_thr=5,
    cache_dir=None,
):

    output_imgs = load_images(
        folder_or_list=files,
        size=image_size,
        verbose=verbose,
    )

    pairs = make_pairs(
        output_imgs,
        scene_graph=scene_graph,
        prefilter=prefilter,
        symmetrize=symmetrize,
    )

    if cache_dir is None:
        cache_dir = tempfile.mkdtemp(prefix="mast3r_cache_")
    os.makedirs(cache_dir, exist_ok=True)

    # model = AsymmetricMASt3R.from_pretrained(WEIGHT_PATH).to(device)
    # model.eval()

    model = _get_model(device=device)

    scene = sparse_global_alignment(
        imgs=files,
        pairs_in=pairs,
        cache_path=cache_dir,
        model=model,
        # learning rate for coarse global alignnment (3D matching)
        lr1=learning_rate_global_align,
        # iterations for coarse global alignnment (3D matching)
        niter1=num_iter_global_align,
        # learning rate for refinement (2d reproj error)
        lr2=learning_rate_refinement,
        # #iterations for refinement (2d reproj error)
        niter2=num_iter_refinement,
        device=device,
        opt_depth=opt_depth,
        shared_intrinsics=shared_intrinsics,
        matching_conf_thr=matching_conf_thr,
    )

    # basic
    imgs = scene.imgs
    intrinsics = to_numpy(scene.intrinsics)
    extrinsics = to_numpy(scene.get_im_poses())

    # dense info
    output = to_numpy(scene.get_dense_pts3d())
    dense_pts3d, dense_depthmaps, dense_confs = output

    # fmt: off
    R = {
        # basic info
        "imgs": imgs,  # [(H, W, 3), (H, W, 3), ... (H, W, 3)]
        "intrinsics": intrinsics,  # (N, 3, 3)
        "extrinsics": extrinsics,  # (N, 4, 4),

        # dense info
        "dense_pts3d": dense_pts3d,  # [(H * W, 3), (H * W, 3), ..., (H * W, 3)]
        "dense_depthmaps": dense_depthmaps,  # [(H * W), (H * W), ..., (H * W)]
        "dense_confs": dense_confs,  # [(H, W), (H, W), ..., (H, W)]
    }
    # fmt: on

    shutil.rmtree(cache_dir)

    R["imgs"] = np.stack(R["imgs"])
    R["dense_pts3d"] = np.stack(R["dense_pts3d"])
    R["dense_depthmaps"] = np.stack(R["dense_depthmaps"])
    R["dense_confs"] = np.stack(R["dense_confs"])

    return R
