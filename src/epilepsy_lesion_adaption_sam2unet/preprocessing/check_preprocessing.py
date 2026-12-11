"""
Author: Paul Korte
"""


from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from numpy.typing import NDArray
import nibabel as nib
import math

from epilepsy_lesion_adaption_sam2unet.general.constants import DIR_DATA_PROCESSED
from epilepsy_lesion_adaption_sam2unet.general.helper import get_paths_nifti

# Differences in brightness are caused by imshow() automatically scaling the intensity range
# So you cannot compare intensity values based on this setup
# You can only evaluate orientation, position, and whether a processing step was executed
# For example you can immediately see the brain extraction or the background halo after resampling






def identify_center_index(arr: NDArray, axes_to_collapse: tuple[int]) -> int:
    
    clipped = np.clip(arr, a_min=0, a_max=None)
    collapsed = np.mean(clipped, axis=axes_to_collapse)
    
    non_zero_indices = np.where(collapsed > 0)[0]
    #print(non_zero_indices, type(non_zero_indices))[0]
    
    first_idx = non_zero_indices[0]
    last_idx = non_zero_indices[-1]
    
    center_idx = (first_idx + last_idx) // 2
    #print(center_idx)
    return int(center_idx)

def check_singular_pipeline(dir_preprocessing_workflow, out_dir, n_cols=3) -> None:
    
    dir_preprocessing_workflow = Path(dir_preprocessing_workflow)
    out_dir = Path(out_dir)
    
    with PdfPages((out_dir / "qc_report_preprocessing_workflow.pdf")) as pdf:
        nifti_files = sorted([p for p in dir_preprocessing_workflow.rglob("*.nii.gz") 
                                            if "mask" not in p.name and "roi" not in p.name],
                                            key=lambda x: (0 if "T1w" in str(x) else 1, len(str(x.name))))
        num_files = len(nifti_files)
        n_rows = math.ceil(num_files / n_cols)
        
        arr_center_calc = nib.load(nifti_files[1]).get_fdata()
        dimensions = [0,1,2]
        for dim in dimensions:

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*4, n_rows*4))
            
            axes = axes.flatten()
            
            
            center = identify_center_index(arr_center_calc, tuple(dimensions[:dim] + dimensions[dim+1:]))                
            for i, file in enumerate(nifti_files):
                arr: NDArray = nib.load(str(file)).get_fdata()
                output_idx = None
                if dim == 0:
                    try:
                        slc = arr[center,:,:]
                        output_idx = center
                    except IndexError:
                        center_independent = arr.shape[dim] // 2
                        slc = arr[center_independent,:,:]
                        output_idx = center_independent
                elif dim == 1:
                    try:
                        slc = arr[:,center,:]
                        output_idx = center
                    except IndexError:
                        center_independent = arr.shape[dim] // 2
                        slc = arr[:,center_independent,:]
                        output_idx = center_independent
                else:
                    try:
                        slc = arr[:,:,center]
                        output_idx = center
                    except IndexError:
                        center_independent = arr.shape[dim] // 2
                        slc = arr[:,:,center_independent]
                        output_idx = center_independent
                
                slc = np.rot90(slc, k=1, axes=(0,1))
                axes[i].imshow(slc, cmap='gray')
                axes[i].set_title(file.name + f" #slc: {output_idx if output_idx is not None else "index_unknown"}", fontsize=7)
        
            for j in range(num_files, len(axes)):
                axes[j].axis('off')
            fig.suptitle(dir_preprocessing_workflow.name)
            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

def check_preprocessing(dir_data_processed = DIR_DATA_PROCESSED, out_dir = DIR_DATA_PROCESSED) -> None:
    
    dir_data_processed = Path(dir_data_processed)
    print(dir_data_processed)
    subjects = [p for p in sorted(dir_data_processed.iterdir()) if p.is_dir()]
    
    out_dir = Path(out_dir)
    with PdfPages((out_dir / "qc_report_preprocessing_final_summary.pdf")) as pdf:
        
        for subject in subjects:
            subject_id: str = subject.name
            
            t1, flair, mask = get_paths_nifti(subject)
            
            t1_arr: NDArray = nib.load(str(t1)).get_fdata()
            flair_arr: NDArray = nib.load(str(flair)).get_fdata()
            
            
            
            if not t1_arr.shape == flair_arr.shape:
                raise ValueError(f"Subject: {subject_id}\n"
                                f"T1-weighted image and T2-weighted FLAIR image must have the same dimensions.\n"
                                f"T1 shape: {t1_arr.shape}, T2 shape: {flair_arr.shape}")

            if mask:
                mask_arr: NDArray = nib.load(mask).get_fdata()
                if set(np.unique(mask_arr)) != {0,1} :
                    raise ValueError(f"Subject: {subject_id}\n"
                                    f"The binary segmentation mask should only contain 2 values: 0 and 1\n"
                                    f"Contains: {np.unique(mask_arr)}")
                if not t1_arr.shape == flair_arr.shape == mask_arr.shape:
                    raise ValueError(f"Subject: {subject_id}\n"
                                    f"Binary segmentation mask must have the same dimensions as T1-weighted image and T2-weighted FLAIR image.\n"
                                    f"T1 shape: {t1_arr.shape}, T2 shape: {flair_arr.shape}, Mask shape: {mask_arr.shape}")
            
            # I simply take one of the center slices of the MRI volume
            
            dim_0_center = identify_center_index(t1_arr, (1,2))
            dim_1_center = identify_center_index(t1_arr, (0,2))
            dim_2_center = identify_center_index(t1_arr, (0,1))
            

            fig, axes = plt.subplots(3,2, figsize=(10,14))
            
            
            
            axes[0,0].imshow(np.rot90(t1_arr[dim_0_center,:,:], k=1, axes=(0,1)), cmap="grey")
            axes[0,0].set_title(f"Sagittal center, slc: {dim_0_center}", fontsize=9)
            
            axes[1,0].imshow(np.rot90(t1_arr[:,dim_1_center,:], k=1, axes=(0,1)), cmap="grey")
            axes[1,0].set_title(f"Coronal center, slc: {dim_1_center}", fontsize=9)
            
            axes[2,0].imshow(np.rot90(t1_arr[:,:,dim_2_center], k=1, axes=(0,1)), cmap="grey")
            axes[2,0].set_title(f"Axial center, slc: {dim_2_center}", fontsize=9)
            
            axes[0,1].imshow(np.rot90(flair_arr[dim_0_center,:,:], k=1, axes=(0,1)), cmap="grey")
            axes[0,1].set_title(f"Sagittal center, slc: {dim_0_center}", fontsize=9)
            
            axes[1,1].imshow(np.rot90(flair_arr[:,dim_1_center,:], k=1, axes=(0,1)), cmap="grey")
            axes[1,1].set_title(f"Coronal center, slc: {dim_1_center}", fontsize=9)
            
            axes[2,1].imshow(np.rot90(flair_arr[:,:,dim_2_center], k=1, axes=(0,1)), cmap="grey")
            axes[2,1].set_title(f"Axial center, slc: {dim_2_center}", fontsize=9)
            
            plt.subplots_adjust(hspace=0.35, wspace=0.3)
            fig.suptitle(f"{subject_id}",fontsize=16, fontweight='bold')
            
            
            for col_idx, title in enumerate(["T1-weighted", "T2-weighted FLAIR"]):
                fig.text(
                    0.29 + col_idx * 0.44, 
                    0.92,                   
                    title,
                    ha='center',
                    fontsize=12,
                    fontweight='bold'
                )
            
            additional_metadata = f"""
            Value range T1w:    min: {t1_arr.min():.3}  max:{t1_arr.max():.3}\n
            Value range T2w FLAIR:  min: {flair_arr.min():.3}   max:{flair_arr.max():.3}
            """
            
            fig.text(0.5, 0, additional_metadata, ha='right', fontsize=10)
        
            
            pdf.savefig(fig)
            plt.close(fig)
            
            
            
if __name__ == "__main__":
    check_preprocessing()
