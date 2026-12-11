from pathlib import Path
import pandas as pd
from collections import defaultdict
import shutil
import re
import epilepsy_lesion_adaption_sam2unet.general.constants as c

def remove_non_fcd_subjects(dir, path_patients_csv, path_controls_csv):
    dir = Path(dir)
    
    regex_flair = re.compile(r"FLAIR.*\.nii\.gz$", re.IGNORECASE)
    regex_t1w   = re.compile(r"T1w.*\.nii\.gz$", re.IGNORECASE)


    subject_dirs = dir.glob("sub*")
    subject_id_path_mapper = {int(str(p.name).split("-")[1]): p for p in subject_dirs}
    
    df_patients = pd.read_csv(path_patients_csv, sep=",")
    df_controls = pd.read_csv(path_controls_csv, sep=",")
   
    
    mask_fcd = df_patients.apply(
        lambda col: col.astype(str).str.contains("fcd", case=False),
    )
    mask_fcd = mask_fcd.any(axis=1)
    df_fcd = df_patients[mask_fcd]

    control_patient_ids = set(df_controls["ID"])
    fcd_patient_ids = set(df_fcd["ID"])
    
    keep_ids = control_patient_ids | fcd_patient_ids
    
    for i, path in subject_id_path_mapper.items():
        if i not in keep_ids:
            shutil.rmtree(path)
            continue
        
       
        subject_file_names = [p.name for p in path.rglob("*")]
        contains_both_modalities = (
            any(regex_flair.search(name) for name in subject_file_names) and
            any(regex_t1w.search(name) for name in subject_file_names)
        )
        
        if not contains_both_modalities:
            pass
            shutil.rmtree(path)
        
    
    subject_dirs_after_filtering = list(dir.glob("sub*"))
    print(f"{len(subject_dirs_after_filtering)} subjects matched our needs")


    
def move_masks_to_subjects(dir, dir_masks):
    
    dir = Path(dir)
    dir_masks = Path(dir_masks)
        
    subject_dirs = list(dir.glob("sub*"))
    subject_ids = [int(p.name.split("-")[1]) for p in subject_dirs]
    
    subject_id_path_mapper = dict(zip(subject_ids, subject_dirs))
    
    
    paths_masks = [p for p in dir_masks.iterdir() if p.name.isnumeric()]
    
    masked_copied = 0
    
    for p in paths_masks:
        subject_id = int(p.name)
        
        if subject_id in subject_id_path_mapper:
            mask_file_name = str(subject_id) + "_MaskInRawData.nii.gz"
            path_mask = p / mask_file_name
            
            dir_target = subject_id_path_mapper[subject_id] / "anat"
            mask_target_path = dir_target / mask_file_name
            if not mask_target_path.exists():
                masked_copied += 1
                shutil.copy(path_mask, dir_target)

    print(f"Copied over {masked_copied} masks to corresponding subject")
    
    
if __name__ == "__main__":
    root = c.DIR_DATA_EVAL_IDEAS_UNPROCESSED
    remove_non_fcd_subjects(root, (root / "Metadata_Release_Anon.csv"), (root / "Metadata_Controls_Release.csv"))
    
    masks = root / "masks"
    move_masks_to_subjects(root, masks)
    
    
    
    
