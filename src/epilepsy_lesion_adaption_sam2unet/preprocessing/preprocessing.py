"""
Author: Paul Korte

Here I implement the main functions used to preprocess MRI images. First, I define a function for each preprocessing step.
The functions all follow the same design: the input to a function is a file in NIfTI format, the file is processed, and
the output is written back to a NIfTI file, with the path to this file returned. To chain the functions, I used the Nipype
library, which provides an easy framework for creating preprocessing pipelines. Each preprocessing step is represented by a
node, for which inputs and outputs (paths to files) are defined. The nodes are then connected through simple mappings
(e.g., the output of node A becomes the input of node B). This design allows for the creation of a modular and easily adaptable
pipeline, provided that the functions already exist. Although many of the preprocessing steps already have Nipype interfaces,
I decided to reimplement them to gain more flexibility and full control over what happens within each function. Additionally,
I wanted to avoid the need to download external software and instead rely solely on Python dependencies. A disadvantage of this
whole approach is the considerable I/O overhead caused by repeatedly writing and reading NIfTI files. Despite this, I still prefer
the approach because of its inherent flexibility, although for preprocessing larger numbers of files, a more efficient solution
might be better.
"""
from typing import Any

from pathlib import Path

from nipype import Node, Workflow
from nipype.interfaces.utility import Function, IdentityInterface
from HD_BET.checkpoint_download import maybe_download_parameters
from HD_BET.hd_bet_prediction import get_hdbet_predictor, hdbet_predict
import torch
import nibabel as nib

from nilearn import datasets
import os
import shutil
import json
import pandas as pd


from epilepsy_lesion_adaption_sam2unet.general.constants import PROJECT_ROOT, DIR_DATA_PROCESSED
from epilepsy_lesion_adaption_sam2unet.general.helper import get_paths_nifti
from epilepsy_lesion_adaption_sam2unet.preprocessing.check_preprocessing import check_singular_pipeline, check_preprocessing


#############################################################
# Functions used in nodes
#############################################################

# Function currently not in use
# The function simply fetches the mni152 template in
# 1x1x1 mm resolution
def fetch_template(out_path = None):
    working_dir = Path().cwd() / "Data" / "templates"
    working_dir.mkdir(parents=True, exist_ok=True)
    
    if out_path is None:
        out_path = working_dir / "mni152_template_brain_only.nii.gz"
        
        if out_path.exists() and out_path.is_file():
            return out_path
        
    mni = datasets.load_mni152_template(resolution=1)

    nib.save(mni, str(out_path))

    return out_path

def reorient_to_ras(in_path: str) -> str:
    """
    This function reorients the axes of an MRI image in NIfTI format to the RAS (Right-Anterior-Superior)
    standard orientation.


    The function takes a NIfTI file as input, performs the above described preprocessing operation,
    writes the processed image back to disk as a new NIfTI file, and returns the path to this 
    output file.
    
    Parameters
    ----------
    in_path : str|Path
        Path to the NifTI file

    Returns
    -------
    str
        Path to the processed NifTI file
    """
    from pathlib import Path
    import nibabel as nib
    import nibabel.orientations as nio
    from nibabel import Nifti1Image
    import numpy as np
    
    # Flag for the later created output_file
    node_id = "ras"
    
    img: Nifti1Image = nib.load(str(in_path))
    arr: np.ndarray = img.get_fdata()
    affine_matrix: np.ndarray = img.affine
    
    
    # Checks the current orientation of the image
    current_orientation: np.ndarray = nio.io_orientation(affine_matrix)
    current_orientation_code = nio.ornt2axcodes(current_orientation)
    # Defines the target orientation
    target_orientation_code = ("R", "A", "S")
    
    
    # Checks if the orientation is already present
    # If not the axes are permuted and flipped
    # to match our target orientation
    if current_orientation_code != target_orientation_code:
        target_orientation: np.ndarray = nio.axcodes2ornt(target_orientation_code)
        transform = nio.ornt_transform(current_orientation, target_orientation)
        arr_transformed = nio.apply_orientation(arr, transform)
        # The affine matrix maps voxel coordinates to world coordinates
        # Using nio.inv_ornt_aff() you get the affine that maps voxel coordinates of the
        # reoriented array to the corresponding coordinates in the old array
        # Both affines are multiplied to correctly map from voxel to world coordinates in one step again
        new_affine_matrix = affine_matrix @ nio.inv_ornt_aff(transform, img.shape)
        
        img = nib.Nifti1Image(arr_transformed, new_affine_matrix)
    
    
    # Definition of the output path
    in_path = Path(in_path)
    out_dir = Path().cwd() / "image"
    out_dir.mkdir(exist_ok=True)

    out_path = out_dir / (in_path.name.replace(".nii.gz", "") + f"_{node_id}.nii.gz")
    out_path = str(out_path.resolve())

    nib.save(img, out_path)
    
    return out_path

# Currently not in use
def bias_field_correction(in_path, mask_path, out_path):
    from pathlib import Path
    import ants
    from ants import ANTsImage
    
    in_path = str(in_path)
    mask_path = str(mask_path)
    img = ants.image_read(in_path)
    mask = ants.image_read(mask_path)
    
    
    img_corrected: ANTsImage = ants.n4_bias_field_correction(
        image=img,
        mask=mask,
        shrink_factor=2,   #! Not the final parameters
        spline_param=200,
    )
    
    #! some out_path logic
    img_corrected.to_file(out_path)
    
    return out_path




def flair_t1_coregistration(in_path_fixed: str,
                            in_path_moving: str) -> tuple[str, str]:
    """
    This function registers one moving MRI image to a fixed MRI images via
    an affine transformation using Advanced Normalization Tools (ANTs) library

    The function takes two NIfTI file as input, performs the above described preprocessing operation,
    writes the processed image and the affine transformation matrix back to disk as a new NIfTI file
    and .mat file respectively. Then returns the path to these output files.
    
    Parameters
    ----------
    in_path_fixed : str
        Path to the fixed MRI image
    in_path_moving : str
        Path to the moving MRI image. The image that gets registered to the fixed image.

    Returns
    -------
    tuple[str, str]
        Paths to both registered moving image and affine transformation matrix
    """
    from pathlib import Path
    import ants
    from ants import ANTsImage
    import shutil
    
    # Flag for the later created output_file
    node_id = "flair_t1_coreg"
    
    
    img_fixed: ANTsImage = ants.image_read(str(in_path_fixed))
    img_moving: ANTsImage = ants.image_read(str(in_path_moving))
    
    # Computing the affine registration transform 
    registration: dict = ants.registration(fixed=img_fixed,
                                          moving=img_moving,
                                          type_of_transform="Affine",
                                          aff_metric='Mattes',                      # Most of these settings are default parameters
                                          aff_iterations=(2100, 1200, 1200, 200),   # The settings are overkill, the algorithm usually converges way before that and then 
                                          aff_shrink_factors=(6, 4, 2, 1),          # automatically returns so it does not hurt performance
                                          aff_smoothing_sigmas=(3, 2, 1, 0),        # If you want to see when your data converges you can uncomment the verbose flag
                                          aff_sampling=32,
                                          aff_random_sampling_rate=0.3,
                                          #verbose=True,
                                          )
    
    
    affine_matrix: list = registration["fwdtransforms"]
    
    #print(len(affine_matrix), "ARE THERE MULTIPLE FILES????????")
    # Applies the computed transform to the moving image
    img_registered: ANTsImage = ants.apply_transforms(
        img_fixed,
        img_moving,
        affine_matrix,
        interpolator="bSpline"
    )

    # Temporary path to the affine matrix
    affine_matrix : str = affine_matrix[0]

    # Setting the output path for the affine matrix
    in_path_moving = Path(in_path_moving)
    out_dir: Path = Path().cwd()
    out_path_mat: Path = out_dir / (in_path_moving.name.split("_")[0] + f"_{node_id}.mat")
    out_path_mat = str(out_path_mat)
    # Copy matrix from temporary dir to a persistent one
    shutil.copy(affine_matrix, out_path_mat)
    
    # Setting output path for the registered/transformed image
    out_path_img = out_dir / (in_path_moving.name.replace(".nii.gz", "") + f"_coreg.nii.gz")
    out_path_img = str(out_path_img)
    
    ants.image_write(img_registered, out_path_img)
    
    return out_path_img, out_path_mat


# Currently not in use
def t1_mni_registration(in_path_fixed, in_path_moving, verbose=False):
    from pathlib import Path
    import ants
    from ants import ANTsImage
    import shutil
    
    
    img_fixed: ANTsImage = ants.image_read(str(in_path_fixed))
    img_moving: ANTsImage = ants.image_read(str(in_path_moving))
    
    registration = ants.registration(fixed=img_fixed,
                                          moving=img_moving,
                                          type_of_transform="Affine",
                                          aff_metric='Mattes',
                                          aff_iterations=(100, 50, 25),    
                                          aff_shrink_factors=(4, 2, 1),
                                          aff_smoothing_sigmas=(2, 1, 0),
                                          verbose=verbose)
    
    img_warped: ANTsImage = ants.apply_transforms(
        fixed=img_fixed,
        moving=img_moving,
        transformlist=registration["fwdtransforms"],
        interpolator="bSpline"
    )
    
    affine_matrix = registration["fwdtransforms"]
    affine_matrix = affine_matrix[0]
    
    in_path_moving = Path(in_path_moving)
    out_dir = Path().cwd()

    out_path_mat = out_dir / (in_path_moving.name.split("_")[0] + f"_t1_mni_reg.mat")
    out_path_mat = str(out_path_mat.resolve())
    shutil.copy(affine_matrix, out_path_mat)
    
    out_path_img = out_dir / (in_path_moving.name.replace(".nii.gz", "") + f"_reg.nii.gz")
    out_path_img = str(out_path_img)
    img_warped.to_file(out_path_img)
    
    return out_path_img, out_path_mat



def apply_transform_to_roi_mask(in_path_fixed: str,
                                in_path_roi_mask: str,
                                in_path_mat: str) -> str:
    """This function applies a pre-computed affine transform to a binary mask.
    
    The function takes the paths to two NIfTI files and one file containing the affine transform matrix as input,
    performs the above described preprocessing operation, writes the processed image back to disk as
    a new NIfTI file, then returns the path to the output files.
    

    Parameters
    ----------
    in_path_fixed : str
        Path to the image to which defines the target space of the transform.
    in_path_roi_mask : str
        Path to the binary mask to which the transform is applied.
    in_path_mat : str
        Path to the .mat file containing the affine matrix for the transform 

    Returns
    -------
    str
        Path to the transformed binary mask. The mask is stored in NIfTI file format.
    """
    
    from pathlib import Path
    import ants
    from ants import ANTsImage
    import numpy as np
    
    node_id = "reg"
    
    img_fixed: ANTsImage = ants.image_read(str(in_path_fixed))
    img_moving: ANTsImage = ants.image_read(str(in_path_roi_mask))
    
    # ants.apply_transforms expects a list of transforms, each transform is given
    # as a path to the corresponding .mat file
    transforms: list[str] = [in_path_mat]
    
    # Applies the transform to the roi_mask
    img_registered: ANTsImage = ants.apply_transforms(
        fixed=img_fixed,
        moving=img_moving,
        transformlist=transforms,
        interpolator="nearestNeighbor"  
    )
    
    # Setting the output path of the transformed roi_mask
    in_path_roi_mask = Path(in_path_roi_mask)
    out_dir = Path().cwd()

    out_path_img = out_dir / (in_path_roi_mask.name.replace(".nii.gz", "") + f"_{node_id}.nii.gz")
    out_path_img = str(out_path_img)
    img_registered.to_file(out_path_img)
    
    return out_path_img



def brain_extraction(in_path: str, hd_bet_predictor) -> tuple[str, str]:
    """This function extracts the brain tissue from a full head MRI image.
    
    The function takes the path to the full head MRI NIfTI file as input,
    performs the above described preprocessing operation, writes the processed image back to disk as
    a new NIfTI file, then returns the path to the output files.

    Parameters
    ----------
    in_path : str
        Path to the full head MRI images in NIfTI format

    Returns
    -------
    tuple[str, str]
        Path to the MRI image that is now stripped from 
    """
    from pathlib import Path
    from HD_BET.hd_bet_prediction import hdbet_predict
    import nibabel as nib

 
    node_id = "bet"
    
    # HD-BET expects a directory as input. Here a clean dir is created in the
    # directory of the input file to avoid any potential file conflicts
    # (If for example multiple NIfTI files exist in this directory)
    
    in_path = Path(in_path)
    in_dir = in_path.parent


    
    out_dir = Path().cwd()
    
    hdbet_predict(
        input_file_or_folder=in_dir,
        output_file_or_folder=out_dir,
        predictor=hd_bet_predictor,
        keep_brain_mask=True,
        compute_brain_extracted_image=True
    )
    """
    hd_bet_command = [
    "hd-bet",                       
    "-i", str(in_dir),
    "-o", str(out_dir),
    "-device", "cuda",   #"cpu",
    "--save_bet_mask",        
    ]
    #"--disable_tta",
    
    subprocess.run(hd_bet_command)
    """
    # The following lines simply identify which file is the mask and which file is the image in
    # the output directory passed to HD-BET
    # The mask file is simply marked with the flag "_bet"
    # The files are then renamed for easy identification
    # The mask file gets the combined flag of "_bet_mask" indicating brain extraction and it being the mask
    # The image file only gets the tag "_bet"
    
    suffix = ".nii.gz"
    
    out_path_mask = [p for p in out_dir.glob("*.nii.gz") if "bet" in p.name][0]
    out_path_mask = out_path_mask.rename((out_path_mask.parent / (out_path_mask.name.replace(".nii.gz", "") + "_mask" + suffix)))
    out_path_mask = str(out_path_mask)

    out_path_img = [p for p in out_dir.glob("*.nii.gz") if "bet" not in p.name][0]
    out_path_img = out_path_img.rename((out_path_img.parent / (out_path_img.name.replace(".nii.gz", "") + f"_{node_id}" + suffix)))
    out_path_img = str(out_path_img)
    
    #mask = nib.load(out_path_mask).get_fdata()

    return out_path_img, out_path_mask
    
def resample_img(in_path: str) -> str:
    """This function resamples an MRI image to an isotropic resolution of 1x1x1mm.
    The function uses B-Spline for interpolation.
    
    The function takes the path to the MRI NIfTI file as input,
    performs the above described preprocessing operation, writes the processed image back to disk as
    a new NIfTI file, then returns the path to the output file.

    Parameters
    ----------
    in_path : str
        Path to the MRI image in NIfTI format

    Returns
    -------
    str
        Path to the resampled MRI image in NIfTI format
    """

    from pathlib import Path
    import ants
    
    node_id = "res"
    
    in_path = str(in_path)
    img = ants.image_read(in_path)

    target_voxel_size = (1.0, 1.0, 1.0)
    img_resampled = ants.resample_image(img, target_voxel_size, use_voxels=False, interp_type=4)
    
    in_path = Path(in_path)
    out_dir = Path().cwd()

    out_path_img = out_dir / (in_path.name.replace(".nii.gz", "") + f"_{node_id}.nii.gz")
    out_path_img = str(out_path_img)
    img_resampled.to_file(out_path_img)
    
    return out_path_img


def resample_mask(in_path: str) -> str:
    """This function resamples a binary mask of an MRI image to an isotropic resolution of 1x1x1mm.
    The function uses nearest neighbor for interpolation.
    
    The function takes the path to the MRI NIfTI file as input,
    performs the above described preprocessing operation, writes the processed image back to disk as
    a new NIfTI file, then returns the path to the output file.
    Parameters
    ----------
    in_path : str
        Path to the binary mask in NIfTI format

    Returns
    -------
    str
        Path to the resampled binary mask in NIfTI format
    """
    from pathlib import Path
    import ants

    node_id = "res"
    
    img = ants.image_read(in_path)
    
    target_voxel_size = (1.0, 1.0, 1.0)
    img_resampled = ants.resample_image(img, target_voxel_size, use_voxels=False, interp_type=1)
    arr = img_resampled.numpy()
    
    in_path = Path(in_path)
    out_dir = Path().cwd()

    out_path_img = out_dir / (in_path.name.replace(".nii.gz", "") + f"_{node_id}.nii.gz")
    img_resampled.to_file(str(out_path_img))
    
    out_path_img = str(out_path_img)
    return out_path_img

def crop(
    in_path_t1: str,
    in_path_flair: str,
    in_path_roi_mask: str,
    in_path_bet_mask: str,
):
    import nibabel as nib
    import numpy as np
    from pathlib import Path
    from monai.transforms import Compose, LoadImaged, EnsureTyped, CropForegroundd

    node_id = "crp"

    all_keys = ["t1", "flair", "roi_mask", "bet_mask"]


    paths_dict = {
        "t1": in_path_t1,
        "flair": in_path_flair,
        "bet_mask": in_path_bet_mask,
    }

    if in_path_roi_mask:
        paths_dict["roi_mask"] = in_path_roi_mask

    keys_to_process = list(paths_dict.keys())

    transforms = Compose([
        LoadImaged(keys=keys_to_process),
        EnsureTyped(keys=keys_to_process, track_meta=True),
        CropForegroundd(
            keys=keys_to_process,
            source_key="bet_mask",
            margin=10,
        ),
    ])

    cropped = transforms(paths_dict)

    out_dir = Path().cwd()
    out_paths = []

    for key in all_keys:
        if key not in paths_dict:
            out_paths.append("")
            continue

        meta_tensor = cropped[key]
        affine = meta_tensor.meta["affine"]

        out_path = out_dir / (
            Path(paths_dict[key]).stem.replace(".nii", "") + f"_{node_id}.nii.gz"
        )

        nib.save(
            nib.Nifti1Image(meta_tensor.numpy(), affine),
            out_path,
        )

        out_paths.append(str(out_path))

    return tuple(out_paths)

def z_normalization(in_path_img: str, in_path_mask: str, apply_z_normalization: bool) -> str:
    """This function computes a z-normalized MRI image. Mean and standard deviation
    are calculated only from the brain tissue. To achieve this the binary mask obtained
    during brain extraction is used. Additionally to avoid very low or very large values in the MRI
    image to dominate the standard deviation only the value range between the 0.5 and 99.5 percentile
    are considered for mean and standard deviation calculations.
    
    The function takes the path to the MRI image and the binary mask as input,
    performs the above described preprocessing operation, writes the processed image back to disk as
    a new NIfTI file, then returns the path to the output file.

    Parameters
    ----------
    in_path_img : str
        Path to the MRI images in NIfTI format
    in_path_mask : str
        Path to the binary mask in NIfTI format

    Returns
    -------
    str
        Path to the z-normalized MRI image in NIfTI format
    """
    import nibabel as nib
    from nibabel import Nifti1Image
    import numpy as np
    from pathlib import Path
    
    node_id = "norm"
  
    img: Nifti1Image = nib.load(in_path_img)
    arr_img = img.get_fdata().astype(np.float32)
    
    mask: Nifti1Image = nib.load(in_path_mask)
    arr_mask = mask.get_fdata().astype(bool)

    
    # Only brain region is considered for mean and standard deviation calculations
    # Also only values in the 0.5 to 99.5 percentile range are included in mean and
    # std calculations to reduce influence of large outliers
    brain_section: np.ndarray = arr_img[arr_mask] 
    
    sum_voxels = float(brain_section.sum())
    sum_voxels_squared = float((brain_section**2).sum())
    
    p_low, p_high = np.percentile(brain_section, (0.5, 99.5))
    brain_section = np.clip(brain_section, p_low, p_high)
    
    mean = brain_section.mean()
    std = brain_section.std()
    
    n_voxels = int(arr_mask.sum())
    sum_voxels_clipped = float(brain_section.sum())
    sum_voxels_squared_clipped = float((brain_section**2).sum())
    
    
    
    
    
        
    if apply_z_normalization:
        if std > 0:  # Avoid division by zero
            arr_img[arr_mask] = (arr_img[arr_mask] - mean) / std
            
        else:
            # Handle edge case of zero std (uniform image)
            arr_img = arr_img - mean
            
    arr_img[~arr_mask] = 0
    img_normalized = nib.Nifti1Image(arr_img, img.affine, img.header.copy())
    img_normalized.set_data_dtype(np.float32)
    

    
    in_path = Path(in_path_img)
    out_dir = Path().cwd()

    out_path_img = out_dir / (in_path.name.replace(".nii.gz", "") + f"_{node_id}.nii.gz")
    out_path_img = str(out_path_img)
    nib.save(img_normalized, out_path_img)
    return out_path_img, (float(mean),float(std)), (n_voxels, sum_voxels, sum_voxels_squared, sum_voxels_clipped, sum_voxels_squared_clipped)


def generate_plane_wise_metadata(in_path_t1: str,
                                 in_path_flair: str,
                                 in_path_mask: str,
                                 in_path_bet_mask: str,
                                 in_path_flair_t1_transform: str,
                                 subject_id: str,
                                 out_dir: str,
                                 project_root: str,
                                 mean_std_t1: tuple[float,float],
                                 mean_std_flair: tuple[float,float],
                                 global_statistics_aggregates_t1,
                                 global_statistics_aggregates_flair) -> None:
    """This function creates metadata files for the t1 and flair image and optionally for the mask.
    It creates one file that denotes whether a patient has a lesion or not (whether a mask is present)
    Additionally if a mask is present a per slc metadata file is created, for each slc along each
    of the three axes you get information in which slc the lesion is present and how large the lesion
    is relative to the entire slc.
    
    The function takes the path to the MRI images and the binary segmentation mask as input,
    performs the above described preprocessing operation, writes the processed image back to disk as
    a new NIfTI file, then returns the path to the output file.
    Parameters
    ----------
    in_path_t1 : str
        _description_
    in_path_flair : str
        _description_
    in_path_mask : str
        _description_
    out_dir : str
        _description_
    """
    import nibabel as nib
    from nibabel import Nifti1Image
    import numpy as np
    import pandas as pd
    from pathlib import Path
    import shutil
    
    t1: Nifti1Image = nib.load(in_path_t1)
    flair: Nifti1Image = nib.load(in_path_flair)

    # sanity check
    assert t1.shape == flair.shape, "Dimension mismatch in sink node"
    
    if in_path_mask:
        mask = nib.load(in_path_mask)
        assert mask.shape == t1.shape, "Mask dimension mismatch"
    
    t1_arr = t1.get_fdata().astype(np.float32)
    flair_arr = flair.get_fdata().astype(np.float32)
    
    in_path_t1 = Path(in_path_t1)
    in_path_flair = Path(in_path_flair)
    
 
    subject_id: str = subject_id
    subject_id_num = int(subject_id.split("-")[1])
    
    # Setting up the final output
    out_dir = Path(out_dir)
    project_root: Path = Path(project_root)
    
    
    final_path_bet_mask = out_dir / f"{subject_id}_bet_mask.nii.gz"
    final_path_transform = out_dir / f"{subject_id}_flair_t1_coreg_transform.mat"
    final_path_t1 = out_dir / in_path_t1.name
    final_path_flair = out_dir / in_path_flair.name
    
    # Copy t1 and flair files from the workflow dir
    # to the final output directory
    shutil.copy(in_path_t1, final_path_t1)
    shutil.copy(in_path_flair, final_path_flair)
    
    shutil.copy(in_path_bet_mask, final_path_bet_mask)
    shutil.copy(in_path_flair_t1_transform, final_path_transform)
    
    has_mask = False
    relative_path_mask = pd.NA
    if in_path_mask:
        
        in_path_mask = Path(in_path_mask)
        final_path_mask = out_dir / in_path_mask.name
        shutil.copy(in_path_mask, final_path_mask)
        relative_path_mask = str(final_path_mask.relative_to(project_root))
        has_mask = True
    
    relative_path_t1 = str(final_path_t1.relative_to(project_root))
    relative_path_flair = str(final_path_flair.relative_to(project_root))
    
    relative_path_bet_mask = str(final_path_bet_mask.relative_to(project_root))
    relative_path_transform = str(final_path_transform.relative_to(project_root))
    
    mean_t1, std_t1 = mean_std_t1
    mean_flair, std_flair = mean_std_flair
    
    n_voxels_t1, sum_voxels_t1, sum_voxels_squared_t1, sum_voxels_clipped_t1, sum_voxels_squared_clipped_t1 = global_statistics_aggregates_t1
    n_voxels_flair, sum_voxels_flair, sum_voxels_squared_flair, sum_voxels_clipped_flair, sum_voxels_squared_clipped_flair = global_statistics_aggregates_flair
    
    file_location = [{
        "subject_id": subject_id_num,
        "has_mask": int(has_mask),
        "t1": relative_path_t1,
        "flair": relative_path_flair,
        "mask": relative_path_mask,
        "bet_mask": relative_path_bet_mask,
        "flair_t1_coreg_transform": relative_path_transform,
        "volume_dimensions": t1_arr.shape,
        "mean_t1": mean_t1,
        "std_t1": std_t1,
        "mean_flair": mean_flair,
        "std_flair": std_flair,
        "n_voxels_t1": n_voxels_t1,
        "sum_voxels_t1": sum_voxels_t1,
        "sum_voxels_squared_t1": sum_voxels_squared_t1,
        "sum_voxels_clipped_t1": sum_voxels_clipped_t1,
        "sum_voxels_squared_clipped_t1": sum_voxels_squared_clipped_t1,
        "n_voxels_flair": n_voxels_flair,
        "sum_voxels_flair": sum_voxels_flair,
        "sum_voxels_squared_flair": sum_voxels_squared_flair,
        "sum_voxels_clipped_flair": sum_voxels_clipped_flair,
        "sum_voxels_squared_clipped_flair": sum_voxels_squared_clipped_flair
    }]
    
    
    contains_brain_flair_axis_0 = (np.abs(flair_arr).sum(axis=(1,2)) > 0)
    contains_brain_flair_axis_1 = (np.abs(flair_arr).sum(axis=(0,2)) > 0)
    contains_brain_flair_axis_2 = (np.abs(flair_arr).sum(axis=(0,1)) > 0)
    
    contains_brain_t1_axis_0 = (np.abs(t1_arr).sum(axis=(1,2)) > 0)
    contains_brain_t1_axis_1 = (np.abs(t1_arr).sum(axis=(0,2)) > 0)
    contains_brain_t1_axis_2 = (np.abs(t1_arr).sum(axis=(0,1)) > 0)
    
    
    contains_brain_axis_0: np.ndarray = contains_brain_flair_axis_0 & contains_brain_t1_axis_0
    contains_brain_axis_1: np.ndarray = contains_brain_flair_axis_1 & contains_brain_t1_axis_1
    contains_brain_axis_2: np.ndarray = contains_brain_flair_axis_2 & contains_brain_t1_axis_2
    
    contains_brain = contains_brain_axis_0.tolist() + contains_brain_axis_1.tolist() + contains_brain_axis_2.tolist()
    
    
    df_file_location = pd.DataFrame(file_location)
    df_file_location.to_csv((out_dir / f"{subject_id}_subject_metadata.csv"), index=False)
    
    if not in_path_mask:
        n_total_slcs: int = sum(t1.shape)
        zero_column: list[int] = [0] * n_total_slcs
        data: dict = {
        "subject_id": [subject_id_num] * n_total_slcs,
        "axis": ([0] * t1.shape[0]) + ([1]*t1.shape[1]) + ([2]*t1.shape[2]),
        "slc_index": list(range(t1.shape[0])) + list(range(t1.shape[1])) + list(range(t1.shape[2])),
        "roi_present": zero_column,
        "num_pixels_roi": zero_column,
        "roi_fraction": zero_column,
        "contains_brain": contains_brain,
        }
        
        df = pd.DataFrame(data)
        df.to_csv((out_dir / f"{subject_id}_slc_metadata.csv"), index=False)
        
        return 
    
    
    
    axis: list[int] = []
    slc_index: list[int] = []
    roi_present: list[int] = []
    
    # Captures the fraction of roi pixels to non-roi pixels in 
    roi_fraction: list[float] = []
    num_pixels = []
    
    
    mask_arr: np.ndarray = mask.get_fdata().astype(bool)
    
    for i in range(3):
        
        for j in range(mask_arr.shape[i]):
            if i == 0:
                plane = mask_arr[j,:,:]
            elif i == 1:
                plane = mask_arr[:,j,:]
            else:
                plane = mask_arr[:,:,j]
            
            n_pix = plane.sum()
            roi_frac = n_pix / plane.size
            roi_pres = n_pix > 0
            num_pixels.append(int(n_pix))
            roi_fraction.append(float(roi_frac))
            roi_present.append(int(roi_pres))
        
        slc_index.extend(range(mask_arr.shape[i]))    
        axis.extend([i] * mask_arr.shape[i])   
        
        
    
    data: dict = {
        "subject_id": [subject_id_num] * len(axis),
        "axis": axis,
        "slc_index": slc_index,
        "roi_present": roi_present,
        "num_pixels_roi": num_pixels,
        "roi_fraction": roi_fraction,
        "contains_brain": contains_brain,
    }
    

    df = pd.DataFrame(data)
    df.to_csv((out_dir / f"{subject_id}_slc_metadata.csv"), index=False)
    

def check_roi_mask_not_pruned(in_path_roi_mask: str, in_path_bet_mask: str, out_dir: str, subject_id: str) -> None:
    """

    Parameters
    ----------
    in_path_roi_mask : str
        _description_
    in_path_bet_mask : str
        _description_
    out_dir : str
        _description_

    Returns
    -------
    _type_
        _description_
    """
    
    from pathlib import Path
    import nibabel as nib
    import numpy as np
    import json
    
    
    
    roi_mask_arr = nib.load(str(in_path_roi_mask)).get_fdata().astype(bool)
    bet_mask_arr = nib.load(str(in_path_bet_mask)).get_fdata().astype(bool)
    
    flag = np.all(bet_mask_arr[roi_mask_arr])
    
    size_roi = int(roi_mask_arr.sum())
    size_pruned_region = int(roi_mask_arr[~bet_mask_arr].sum())
    
    ratio_pruned = float(size_pruned_region / size_roi) if size_roi > 0 else 0.0 
    
    out = {
        "subject": subject_id,
        "roi_mask_pruned": not flag,
        "size_roi": size_roi,
        "size_pruned_region": size_pruned_region,
        "ratio_pruned": ratio_pruned
    }
    
    out_dir = Path(out_dir)
    out_path = out_dir / f"{subject_id}_flags.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=4)
        
    return None
    

#############################################################
# Workflow builder for one subject
#############################################################
 


def create_subject_workflow(subject_dir: Path,
                            out_dir: Path, 
                            working_dir: Path,
                            project_root: Path,
                            subject_id: str,
                            apply_z_normalization,
                            hd_bet_predictor) -> Workflow:

    
    t1, flair, mask = get_paths_nifti(subject_dir)
    out_dir = Path(out_dir) 
    out_dir.mkdir(exist_ok=True)
    
    #############################################################
    # Node definitions
    #############################################################
    # In the following part all nodes of the pipeline are defined
    # For each node you define inputs and outputs and the function
    # which is called by the node
    # Each input and output gets a string key that can be later
    # used to map from outputs of one node to the inputs of another node
    # These keys are then under the hood use to map to the corresponding
    # file path
    
    # Input node
    node_wf_inputs = Node(
        IdentityInterface(fields=["t1_file", "flair_file", "roi_mask_file", "out_dir", "project_root", "subject_id", "apply_z_normalization", "hd_bet_predictor"]),
        name="wf_inputs"
    )
    
    # Initial input to the pipeline
    node_wf_inputs.inputs.t1_file = str(t1)
    node_wf_inputs.inputs.flair_file = str(flair)
    node_wf_inputs.inputs.roi_mask_file = str(mask) if mask else ""  
    node_wf_inputs.inputs.out_dir = str(out_dir)
    node_wf_inputs.inputs.project_root = str(project_root)
    node_wf_inputs.inputs.subject_id = subject_id
    node_wf_inputs.inputs.apply_z_normalization = apply_z_normalization
    node_wf_inputs.inputs.hd_bet_predictor = hd_bet_predictor
   
    node_reorient_t1 = Node(
        Function(["in_path"], ["out_path"], reorient_to_ras),
        "reorient_t1"
    )
    node_reorient_flair = Node(
        Function(["in_path", "out_path"], ["out_path"], reorient_to_ras),
        "reorient_flair"
    )
    
    if mask:
        node_reorient_roi_mask = Node(
            Function(["in_path", "out_path"], ["out_path"], reorient_to_ras),
            "reorient_roi_mask"
        )
        
    
    node_bet_t1 = Node(
        Function(["in_path", "hd_bet_predictor"], ["out_path_img", "out_path_mask"], brain_extraction),
        "bet_t1"
    )

    node_bet_flair = Node(
        Function(["in_path", "hd_bet_predictor"], ["out_path_img", "out_path_mask"], brain_extraction),
        "bet_flair"
    )
    
    if  mask:
        node_check_roi_mask_pruning = Node(
            Function(["in_path_roi_mask", "in_path_bet_mask", "out_dir", "subject_id"], [], check_roi_mask_not_pruned),
            "check_roi_mask_pruning"
        )


    """
    node_bias_corr_t1 = Node(
        Function(["in_path", "mask_path", "out_path"], ["out_path"], bias_field_correction),
        "bias_corr_t1"
    )

    node_bias_corr_flair = Node(
        Function(["in_path", "mask_path", "out_path"], ["out_path"], bias_field_correction),
        "bias_corr_flair"
    )
    """

    node_coreg_flair_t1 = Node(
        Function(["in_path_fixed", "in_path_moving"], ["out_path_img", "out_path_mat"], flair_t1_coregistration), 
        "coreg_flair_t1"
    )
    node_apply_transform_mask = Node(
        Function(["in_path_fixed", "in_path_roi_mask", "in_path_mat"],["out_path"], apply_transform_to_roi_mask),
        "apply_transform_mask"
    )
    
    
    
    node_resample_t1 = Node(
        Function(["in_path"], ["out_path_img"], resample_img),
        "resample_t1"
    )
    node_resample_flair = Node(
        Function(["in_path"], ["out_path_img"], resample_img),
        "resample_flair"
    )
    if mask:
        node_resample_roi_mask = Node(
            Function(["in_path"], ["out_path_img"], resample_mask),
            "resample_roi_mask"
        )
    node_resample_t1_bet_mask = Node(
        Function(["in_path"], ["out_path_img"], resample_mask),
        "resample_t1_bet_mask"
    )
    
    
    
    node_crop = Node(
        Function(["in_path_t1", "in_path_flair", "in_path_roi_mask", "in_path_bet_mask"],
                 ["out_path_t1", "out_path_flair", "out_path_roi_mask", "out_path_bet_mask"], crop),
        "crop"
    )

  
    node_normalize_t1 = Node(
        Function(["in_path_img", "in_path_mask", "apply_z_normalization"],["out_path_img", "mean_std", "global_statistics_aggregates"], z_normalization),
        "normalize_t1"
    )
    node_normalize_flair = Node(
        Function(["in_path_img", "in_path_mask", "apply_z_normalization"],["out_path_img", "mean_std", "global_statistics_aggregates"], z_normalization),
        "normalize_flair"
    )
    
    
    # Output node of the pipeline
    node_sink = Node(
        interface=Function(input_names=["in_path_t1", "in_path_flair", "in_path_mask",
                                        "in_path_bet_mask", "in_path_flair_t1_transform",
                                        "subject_id", "out_dir", "project_root",
                                        "mean_std_t1", "mean_std_flair",
                                        "global_statistics_aggregates_t1",
                                        "global_statistics_aggregates_flair"],
                           output_names=["tmp_subject_dir"],
                           function=generate_plane_wise_metadata),
        name="sink"
    )
    


    wf = Workflow(name=subject_dir.parent.name, base_dir=str(working_dir))
    
    #############################################################
    # Connections between nodes
    #############################################################
    
    # It is theoretically possible to aggregate the statements
    # in fewer .connect() functions. The rational behind this
    # is to group connections relating to a pair of nodes    
    
    
    # Input node -> reorientation to RAS
    wf.connect([
        (node_wf_inputs, node_reorient_t1, [("t1_file", "in_path")]),
        (node_wf_inputs, node_reorient_flair, [("flair_file", "in_path")]),
    ])
    
    if mask:
        wf.connect([
            (node_wf_inputs, node_reorient_roi_mask, [("roi_mask_file", "in_path")]),
        ])
    
    
    # Reorient to RAS -> brain extraction 
    wf.connect([
        (node_reorient_t1, node_bet_t1, [("out_path", "in_path")]),
        (node_wf_inputs, node_bet_t1, [("hd_bet_predictor", "hd_bet_predictor")]),
        (node_reorient_flair, node_bet_flair, [("out_path", "in_path")]),
        (node_wf_inputs, node_bet_flair, [("hd_bet_predictor", "hd_bet_predictor")]),
    ])
    
    
    # Brain extraction -> coregistration
    wf.connect([
        (node_bet_t1, node_coreg_flair_t1, [("out_path_img","in_path_fixed")]),
        (node_bet_flair, node_coreg_flair_t1, [("out_path_img","in_path_moving")]),
    ])
    
    if mask:
        # If a mask is present the transform computed during t1-flair coregistration is
        # also applied to the binary segmentation mask
        wf.connect([
            (node_bet_t1, node_apply_transform_mask, [("out_path_img","in_path_fixed")]),
            (node_reorient_roi_mask, node_apply_transform_mask, [("out_path", "in_path_roi_mask")]),
            (node_coreg_flair_t1, node_apply_transform_mask, [("out_path_mat", "in_path_mat")])
        ])
    
        # Check for pruning of roi mask during brain extraction
        wf.connect([
            (node_reorient_roi_mask, node_check_roi_mask_pruning, [("out_path", "in_path_roi_mask")]),
            (node_bet_flair, node_check_roi_mask_pruning, [("out_path_mask", "in_path_bet_mask")]),
            (node_wf_inputs, node_check_roi_mask_pruning, [("out_dir", "out_dir"), ("subject_id", "subject_id")])
        ])
    
  
    # Brain extraction -> Resampling
    wf.connect([
        (node_bet_t1, node_resample_t1,[("out_path_img","in_path")]),
        (node_bet_t1, node_resample_t1_bet_mask,[("out_path_mask","in_path")]),
        (node_coreg_flair_t1, node_resample_flair,[("out_path_img", "in_path")]),
    ])
    
    if mask:
        wf.connect([
            (node_apply_transform_mask, node_resample_roi_mask,[("out_path", "in_path")]),
        ])
    
    
    wf.connect([
        (node_resample_t1, node_crop, [("out_path_img","in_path_t1")]),
        (node_resample_flair, node_crop, [("out_path_img","in_path_flair")]),
        (node_resample_t1_bet_mask, node_crop, [("out_path_img","in_path_bet_mask")]),
    ])
    
    if mask:
        wf.connect([
            (node_resample_roi_mask, node_crop,[("out_path_img", "in_path_roi_mask")]),
        ])
    else:
        wf.connect([
            (node_wf_inputs, node_crop,[("roi_mask_file", "in_path_roi_mask")]),
        ])
    
 
    # Resample -> z-normalization 
    wf.connect([
        (node_crop, node_normalize_t1, [("out_path_t1","in_path_img")]),
        (node_crop, node_normalize_t1, [("out_path_bet_mask","in_path_mask")]),
        (node_wf_inputs, node_normalize_t1, [("apply_z_normalization","apply_z_normalization")]),
    ])
  
    wf.connect([
        (node_crop, node_normalize_flair, [("out_path_flair","in_path_img")]),
        (node_crop, node_normalize_flair, [("out_path_bet_mask","in_path_mask")]),
        (node_wf_inputs, node_normalize_flair, [("apply_z_normalization","apply_z_normalization")]),
    ])
    
    # z-normalization -> sink node
    wf.connect([
        (node_normalize_t1, node_sink, [("out_path_img", "in_path_t1"), ("mean_std", "mean_std_t1"), ("global_statistics_aggregates","global_statistics_aggregates_t1")]),
        (node_normalize_flair, node_sink, [("out_path_img", "in_path_flair"), ("mean_std", "mean_std_flair"), ("global_statistics_aggregates","global_statistics_aggregates_flair")]),
        (node_crop, node_sink, [("out_path_bet_mask", "in_path_bet_mask")]),
        (node_coreg_flair_t1, node_sink, [("out_path_mat", "in_path_flair_t1_transform")]),
        (node_wf_inputs, node_sink, [("subject_id", "subject_id"),("out_dir", "out_dir"), ("project_root", "project_root")]),
    ])
    
    if mask:
        wf.connect([
            (node_crop, node_sink, [("out_path_roi_mask", "in_path_mask")])
        ])
    else: 
        wf.connect([
            (node_wf_inputs, node_sink, [("roi_mask_file", "in_path_mask")])
        ])
    
        
    return wf


def create_subject_workflow_ideas(subject_dir: Path,
                            out_dir: Path, 
                            working_dir: Path,
                            project_root: Path,
                            subject_id: str,
                            apply_z_normalization,
                            hd_bet_predictor,
                            ) -> Workflow:

    
    t1, flair, mask = get_paths_nifti(subject_dir)
    out_dir = Path(out_dir) 
    out_dir.mkdir(exist_ok=True)
    
    
    t1_arr = nib.load(str(t1)).get_fdata()
    flair_arr = nib.load(str(flair)).get_fdata()
    if mask:
        mask_arr = nib.load(str(mask)).get_fdata()
        

    #############################################################
    # Node definitions
    #############################################################
    # In the following part all nodes of the pipeline are defined
    # For each node you define inputs and outputs and the function
    # which is called by the node
    # Each input and output gets a string key that can be later
    # used to map from outputs of one node to the inputs of another node
    # These keys are then under the hood use to map to the corresponding
    # file path
    
    # Input node
    node_wf_inputs = Node(
        IdentityInterface(fields=["t1_file", "flair_file", "roi_mask_file", "out_dir", "project_root", "subject_id", "apply_z_normalization", "hd_bet_predictor"]),
        name="wf_inputs"
    )
    
    # Initial input to the pipeline
    node_wf_inputs.inputs.t1_file = str(t1)
    node_wf_inputs.inputs.flair_file = str(flair)
    node_wf_inputs.inputs.roi_mask_file = str(mask) if mask else ""  
    node_wf_inputs.inputs.out_dir = str(out_dir)
    node_wf_inputs.inputs.project_root = str(project_root)
    node_wf_inputs.inputs.subject_id = subject_id
    node_wf_inputs.inputs.apply_z_normalization = apply_z_normalization
    node_wf_inputs.inputs.hd_bet_predictor = hd_bet_predictor
   
    node_reorient_t1 = Node(
        Function(["in_path"], ["out_path"], reorient_to_ras),
        "reorient_t1"
    )
    node_reorient_flair = Node(
        Function(["in_path", "out_path"], ["out_path"], reorient_to_ras),
        "reorient_flair"
    )
    
    if mask:
        node_reorient_roi_mask = Node(
            Function(["in_path", "out_path"], ["out_path"], reorient_to_ras),
            "reorient_roi_mask"
        )
        
    
    node_bet_t1 = Node(
        Function(["in_path", "hd_bet_predictor"], ["out_path_img", "out_path_mask"], brain_extraction),
        "bet_t1"
    )

    node_bet_flair = Node(
        Function(["in_path", "hd_bet_predictor"], ["out_path_img", "out_path_mask"], brain_extraction),
        "bet_flair"
    )
    
    if  mask:
        node_check_roi_mask_pruning = Node(
            Function(["in_path_roi_mask", "in_path_bet_mask", "out_dir", "subject_id"], [], check_roi_mask_not_pruned),
            "check_roi_mask_pruning"
        )


    """
    node_bias_corr_t1 = Node(
        Function(["in_path", "mask_path", "out_path"], ["out_path"], bias_field_correction),
        "bias_corr_t1"
    )

    node_bias_corr_flair = Node(
        Function(["in_path", "mask_path", "out_path"], ["out_path"], bias_field_correction),
        "bias_corr_flair"
    )
    """

    node_coreg_flair_t1 = Node(
        Function(["in_path_fixed", "in_path_moving"], ["out_path_img", "out_path_mat"], flair_t1_coregistration), 
        "coreg_flair_t1"
    )
    node_apply_transform_mask = Node(
        Function(["in_path_fixed", "in_path_roi_mask", "in_path_mat"],["out_path"], apply_transform_to_roi_mask),
        "apply_transform_mask"
    )
    
    
    
    node_resample_t1 = Node(
        Function(["in_path"], ["out_path_img"], resample_img),
        "resample_t1"
    )
    node_resample_flair = Node(
        Function(["in_path"], ["out_path_img"], resample_img),
        "resample_flair"
    )
    if mask:
        node_resample_roi_mask = Node(
            Function(["in_path"], ["out_path_img"], resample_mask),
            "resample_roi_mask"
        )
    node_resample_t1_bet_mask = Node(
        Function(["in_path"], ["out_path_img"], resample_mask),
        "resample_t1_bet_mask"
    )
    
    
    
    node_crop = Node(
        Function(["in_path_t1", "in_path_flair", "in_path_roi_mask", "in_path_bet_mask"],
                 ["out_path_t1", "out_path_flair", "out_path_roi_mask", "out_path_bet_mask"], crop),
        "crop"
    )

  
    node_normalize_t1 = Node(
        Function(["in_path_img", "in_path_mask", "apply_z_normalization"],["out_path_img", "mean_std", "global_statistics_aggregates"], z_normalization),
        "normalize_t1"
    )
    node_normalize_flair = Node(
        Function(["in_path_img", "in_path_mask", "apply_z_normalization"],["out_path_img", "mean_std", "global_statistics_aggregates"], z_normalization),
        "normalize_flair"
    )
    
    
    # Output node of the pipeline
    node_sink = Node(
        interface=Function(input_names=["in_path_t1", "in_path_flair", "in_path_mask",
                                        "in_path_bet_mask","in_path_flair_t1_transform",
                                        "subject_id", "out_dir", "project_root",
                                        "mean_std_t1", "mean_std_flair",
                                        "global_statistics_aggregates_t1",
                                        "global_statistics_aggregates_flair"],
                           output_names=["tmp_subject_dir"],
                           function=generate_plane_wise_metadata),
        name="sink"
    )
    


    wf = Workflow(name=subject_dir.parent.name, base_dir=str(working_dir))
    
    #############################################################
    # Connections between nodes
    #############################################################
    
    # It is theoretically possible to aggregate the statements
    # in fewer .connect() functions. The rational behind this
    # is to group connections relating to a pair of nodes    
    
    
    # Input node -> reorientation to RAS
    wf.connect([
        (node_wf_inputs, node_reorient_t1, [("t1_file", "in_path")]),
        (node_wf_inputs, node_reorient_flair, [("flair_file", "in_path")]),
    ])
    
    if mask:
        wf.connect([
            (node_wf_inputs, node_reorient_roi_mask, [("roi_mask_file", "in_path")]),
        ])
    
    
    # Reorient to RAS -> brain extraction 
    wf.connect([
        (node_reorient_t1, node_bet_t1, [("out_path", "in_path")]),
        (node_wf_inputs, node_bet_t1, [("hd_bet_predictor", "hd_bet_predictor")]),
        (node_reorient_flair, node_bet_flair, [("out_path", "in_path")]),
        (node_wf_inputs, node_bet_flair, [("hd_bet_predictor", "hd_bet_predictor")]),
    ])
    
    
    # Brain extraction -> coregistration
    wf.connect([
        (node_bet_t1, node_coreg_flair_t1, [("out_path_img","in_path_fixed")]),
        (node_bet_flair, node_coreg_flair_t1, [("out_path_img","in_path_moving")]),
    ])
    
    """
    
    if mask:
        # If a mask is present the transform computed during t1-flair coregistration is
        # also applied to the binary segmentation mask
        wf.connect([
            (node_bet_t1, node_apply_transform_mask, [("out_path_img","in_path_fixed")]),
            (node_reorient_roi_mask, node_apply_transform_mask, [("out_path", "in_path_roi_mask")]),
            (node_coreg_flair_t1, node_apply_transform_mask, [("out_path_mat", "in_path_mat")])
        ])
    
        # Check for pruning of roi mask during brain extraction
    """
        
    if mask:
        wf.connect([
            (node_reorient_roi_mask, node_check_roi_mask_pruning, [("out_path", "in_path_roi_mask")]),
            (node_bet_t1, node_check_roi_mask_pruning, [("out_path_mask", "in_path_bet_mask")]),
            (node_wf_inputs, node_check_roi_mask_pruning, [("out_dir", "out_dir"), ("subject_id", "subject_id")])
        ])
    
  
    # Brain extraction -> Resampling
    wf.connect([
        (node_bet_t1, node_resample_t1,[("out_path_img","in_path")]),
        (node_bet_t1, node_resample_t1_bet_mask,[("out_path_mask","in_path")]),
        (node_coreg_flair_t1, node_resample_flair,[("out_path_img", "in_path")]),
    ])
    
    if mask:
        wf.connect([
            (node_reorient_roi_mask, node_resample_roi_mask,[("out_path", "in_path")]),
        ])
    
    
    wf.connect([
        (node_resample_t1, node_crop, [("out_path_img","in_path_t1")]),
        (node_resample_flair, node_crop, [("out_path_img","in_path_flair")]),
        (node_resample_t1_bet_mask, node_crop, [("out_path_img","in_path_bet_mask")]),
    ])
    
    if mask:
        wf.connect([
            (node_resample_roi_mask, node_crop,[("out_path_img", "in_path_roi_mask")]),
        ])
    else:
        wf.connect([
            (node_wf_inputs, node_crop,[("roi_mask_file", "in_path_roi_mask")]),
        ])
    
    
    # Resample -> z-normalization 
    wf.connect([
        (node_crop, node_normalize_t1, [("out_path_t1","in_path_img")]),
        (node_crop, node_normalize_t1, [("out_path_bet_mask","in_path_mask")]),
        (node_wf_inputs, node_normalize_t1, [("apply_z_normalization","apply_z_normalization")]),
    ])
  
    wf.connect([
        (node_crop, node_normalize_flair, [("out_path_flair","in_path_img")]),
        (node_crop, node_normalize_flair, [("out_path_bet_mask","in_path_mask")]),
        (node_wf_inputs, node_normalize_flair, [("apply_z_normalization","apply_z_normalization")]),
    ])
    
    # z-normalization -> sink node
    wf.connect([
        (node_normalize_t1, node_sink, [("out_path_img", "in_path_t1"), ("mean_std", "mean_std_t1"), ("global_statistics_aggregates","global_statistics_aggregates_t1")]),
        (node_normalize_flair, node_sink, [("out_path_img", "in_path_flair"), ("mean_std", "mean_std_flair"), ("global_statistics_aggregates","global_statistics_aggregates_flair")]),
        (node_crop, node_sink, [("out_path_bet_mask", "in_path_bet_mask")]),
        (node_coreg_flair_t1, node_sink, [("out_path_mat", "in_path_flair_t1_transform")]),
        (node_wf_inputs, node_sink, [("subject_id", "subject_id"),("out_dir", "out_dir"), ("project_root", "project_root")]),
    ])
    
    if mask:
        wf.connect([
            (node_crop, node_sink, [("out_path_roi_mask", "in_path_mask")])
        ])
    else: 
        wf.connect([
            (node_wf_inputs, node_sink, [("roi_mask_file", "in_path_mask")])
        ])
    
        
    return wf

#############################################################
# Run workflow for all subjects
#############################################################

def run_preprocessing(project_root = PROJECT_ROOT,
                      path_dir_in = None,
                      path_dir_out = None,
                      from_idx = None,
                      to_idx = None,
                      apply_z_normalization = False,
                      create_wf = create_subject_workflow
                      ) -> None: 
    
    project_root = Path(project_root)
    data_folder = project_root / "Data"
    
    if not path_dir_in:
        data_in: Path = data_folder / "unprocessed"
    else:
        data_in = path_dir_in
        
    if not path_dir_in:
        data_out: Path = data_folder / "processed"
    else:
        data_out = path_dir_out
        
    data_out.mkdir(exist_ok=True, parents=True)
    
    workflows_dir = data_folder / "nipype_workflows"
    workflows_dir.mkdir(exist_ok=True)

    # Sorted list of all subject directories
    subject_dirs = sorted([(p / "anat") for p in data_in.iterdir() if p.is_dir() and "sub" in str(p.name)])

    
    # What you could optionally do is speed up preprocessing using multithreading
    # Up until now I had no time to look up how one can do that
    # But theoretically one could create workflows for each patient and then run
    # the workflows in parallel (but needs quiet a bit of code adjustments)
    count = 0
    

    if from_idx is not None and to_idx is not None:
        subject_dirs = subject_dirs[from_idx:to_idx]
    
    # sets the numbers of cpu threads that itk uses for co-registration
    os.environ['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'] = '16'
        
    device = torch.device("cuda" if  torch.cuda.is_available() else "cpu")
    maybe_download_parameters()
    predictor = get_hdbet_predictor(
        use_tta=True,                 
        device=device,  
        verbose=False
    )
        

    for subject_dir in subject_dirs:

        subject_id = subject_dir.parent.name
        subject_dir_out = data_out / subject_id
        subject_dir_out.mkdir(exist_ok=True, parents=True)
   
        wf = create_wf(subject_dir=subject_dir,
                                     out_dir=subject_dir_out,
                                     working_dir=workflows_dir,
                                     project_root=PROJECT_ROOT,
                                     subject_id=subject_id,
                                     apply_z_normalization=apply_z_normalization,
                                     hd_bet_predictor=predictor)
        wf.run()
        check_singular_pipeline((workflows_dir / subject_id), subject_dir_out)
        shutil.rmtree((workflows_dir / subject_id))
        count +=1



            


def create_summary_pruning_flag(root, file_pattern=".json"):
    root = Path(root)
    if not (root.exists() and root.is_dir() and any(p.is_dir() for p in root.iterdir())):
        return ValueError("Path to root does not exist, is no directory or the directory is empty")
    
    dirs = [p for p in sorted(root.iterdir()) if p.is_dir() and "sub" in p.name]
    
    flags = []
    
    for dir in dirs:
        
        file = list(dir.glob(f"*{file_pattern}*"))
        
        if len(file) == 0:
            continue
        elif len(file) == 1:
            file = file[0]
            with open(file, "r") as f:
                data: dict[str, Any] = json.load(f)
                
                flag = {"subject_id": int(data["subject"].split("-")[1]),
                                        "roi_mask_pruned": data["roi_mask_pruned"]
                                        }
                flags.append(flag)
                
        else:
            raise ValueError(f"More than one .json file detected in dir: {dir}")
        
    df_summary = pd.DataFrame(flags)
    out_path = root / f"summary_flags.csv"
    df_summary.to_csv(str(out_path), sep=",", index=False)
    return out_path


def create_summary_csv(root, file_pattern : str, sep=","):
    root = Path(root)
    if not (root.exists() and root.is_dir() and any(p.is_dir() for p in root.iterdir())):
        return ValueError("Path to root does not exist, is no directory or the directory is empty")
    
    dirs = [p for p in sorted(root.iterdir()) if p.is_dir() and "sub" in p.name]
    files = []
    
    for dir in dirs:
        
        file = list(dir.glob(f"*{file_pattern}*"))
        
        if len(file) != 1:
            raise ValueError(f"Found no or multiple files in the following dir: {dir}")
        
        file = str(file[0])
        df = pd.read_csv(file, sep=sep)
        files.append(df)

    df_summary = pd.concat(files)
    
    out_path = root / f"summary_{file_pattern.strip()}{".csv" if not file_pattern.endswith(".csv") else ""}"
    df_summary.to_csv(str(out_path), sep=",", index=False)
    return out_path
            

if __name__ == "__main__":
    print("Started preprocessing.py")
    run_preprocessing(from_idx=None, to_idx=None, apply_z_normalization=False)
    
    root = Path(DIR_DATA_PROCESSED)
    create_summary_pruning_flag(root=root)
    create_summary_csv(root=root, file_pattern="subject_metadata.csv")
    create_summary_csv(root=root, file_pattern="slc_metadata.csv")
    check_preprocessing()
    print("Finished preprocessing.py")
    