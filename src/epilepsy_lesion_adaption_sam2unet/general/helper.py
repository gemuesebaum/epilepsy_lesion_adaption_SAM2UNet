from pathlib import Path
import re

def get_paths_nifti(directory:Path|str,
                    regex_t1 = r".*T1w.*\.nii\.gz$",
                    regex_flair = r".*FLAIR.*\.nii\.gz$",
                    regex_mask = r".*(Mask|ROI).*\.nii\.gz") -> tuple[Path, Path, Path | None]:
    """This function identifies in each subject directory the t1, flair and optionally
    the mask file in NIfTI format. After identification the paths are returned. If a binary
    segmentation mask is not present None is returned instead.

    Parameters
    ----------
    directory : Path | str
        Path to the subject directory

    Returns
    -------
    tuple[Path, Path, Path | None]
        Tuple containing paths to T1w image, T2w-Flair image and the mask. If mask is not present returns None
        
    """
    directory = Path(directory)
    pattern_t1 = re.compile(regex_t1, re.IGNORECASE)
    t1 = [p for p in directory.iterdir() if re.search(pattern_t1, str(p.name))]
    
    assert len(t1) == 1, f"t1 multiple files found or no files found. Num files: {len(t1)}"
    t1 = t1[0]
    
    pattern_flair = re.compile(regex_flair, re.IGNORECASE)
    flair = [p for p in directory.iterdir() if re.search(pattern_flair, str(p.name))]
    
    assert len(flair) == 1, f"flair multiple files found or no files found. Num files: {len(flair)}"
    flair = flair[0]
    
    pattern_roi_mask = re.compile(regex_mask, re.IGNORECASE)
    mask = [p for p in directory.iterdir() if re.search(pattern_roi_mask, str(p.name))]
    
    assert len(mask) <= 1, f"mask multiple files found. Num files: {len(mask)}"
    
    if len(mask) == 1:
        mask = mask[0]
    else:
        mask = None
    
    return t1, flair, mask