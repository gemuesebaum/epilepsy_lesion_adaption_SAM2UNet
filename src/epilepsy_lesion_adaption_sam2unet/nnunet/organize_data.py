
from pathlib import Path
import re
import shutil
import epilepsy_lesion_adaption_sam2unet.general.constants as c
import nibabel as nib
import numpy as np
import pandas as pd
import ants
import json
   
T1W_RE = r".*T1w.*\.nii\.gz$"
FLAIR_RE = r".*FLAIR\.nii\.gz$"
MASK_IDEAS_RE = r".*Mask.*\.nii\.gz$"
MASK_TRAIN_RE = r".*roi\.nii\.gz$"
MASK_BET_RE = r".*bet_mask\.nii\.gz$"
def organize_data_train(dir_root: str|Path, dir_target: str|Path, id_tag: str = "") -> None:
    """Transforms the file structure of the OpenNeuro dataset: Accession number -> ds004199
    into the file structure required by nnUNetv2.

    Parameters
    ----------
    dir_root : str | Path
        Path to directory of the raw file structure
    dir_target : str | Path
        Path where restructured file structure will be stored
    id_tag : str, optional
        Identifier that can be added to files, by default ""
    """
    
    dir_root = Path(dir_root)
    dir_target = Path(dir_target)
   
    dir_images =  dir_target / "imagesTr"
    dir_masks = dir_target / "labelsTr"
    
    for d in [dir_images, dir_masks]:
        d.mkdir(parents=True, exist_ok=True)
    
    for sub in dir_root.glob("sub*", case_sensitive=False):
        
        images_dir = sub / "anat"
        
        pattern_image = re.compile(FLAIR_RE, re.IGNORECASE)
        image = [p for p in images_dir.iterdir() if pattern_image.search(str(p.name))]
        
        pattern_mask = re.compile(MASK_TRAIN_RE, re.IGNORECASE)
        mask = [p for p in images_dir.iterdir() if pattern_mask.search(str(p.name))]
        
        assert len(image) == 1, f"More than 2 image files found: {image}"
        assert len(mask) <= 1, f"More than 2 mask files found: {mask}"
        
        image = image[0]
        transformed_file_name = id_tag + "_" + image.stem.split("_")[0] + "_0000.nii.gz"
        file_out_image = dir_images / transformed_file_name
        shutil.copy(image, file_out_image)
        
        
        mask_name = id_tag + "_" + image.stem.split("_")[0] + ".nii.gz"
        file_out_mask = dir_masks / mask_name
    
        if len(mask)>0:
            mask = mask[0]
            shutil.copy(mask, file_out_mask)
        else:
            img_nifti = nib.load(image)
            arr_empty_mask = np.zeros(img_nifti.shape, dtype=np.uint8) 
            
            mask_nifti = nib.Nifti1Image(arr_empty_mask, img_nifti.affine, img_nifti.header)
            nib.save(mask_nifti, file_out_mask)
            
            
def organize_data_test(dir_root: str|Path,
                       dir_target: str|Path,
                       subject_metadata: str|Path,
                       id_tag: str="test") -> None:
    """Transforms the file structure of the OpenNeuro dataset: Accession number -> ds005602
    into the file structure required by nnUNetv2.

    Parameters
    ----------
    dir_root : str | Path
        Path to directory of the raw file structure
    dir_target : str | Path
        Path where restructured file structure will be stored
    subject_metadata : str | Path
        Path to subject metadata file
    id_tag : str, optional
        Identifier that can be added to files, by default "test"

    Raises
    ------
    ValueError
        When a path is non-existent
    """
    dir_root = Path(dir_root)
    dir_target = Path(dir_target)
    dir_images = dir_target / "imagesTs"
    dir_images.mkdir(parents=True, exist_ok=True)
    
    df_subject = pd.read_csv(subject_metadata, sep=",")

    for sub_path in dir_root.glob("sub*", case_sensitive=False):
        images_dir = sub_path / "anat"
        if not images_dir.exists(): 
            raise ValueError("Some damn path does not exist")

   
        pattern_image = re.compile(FLAIR_RE, re.IGNORECASE)
        found_images = [p for p in images_dir.iterdir() if pattern_image.search(p.name)]
        
        image_path = found_images[0]

   
        sub_name = image_path.name.split("_")[0] 
  
        sub_id = int(sub_name.split("-")[1])
        row = df_subject.loc[df_subject["subject_id"] == sub_id].iloc[0]
        
        path_transform_mat = str(c.PROJECT_ROOT / row["flair_t1_coreg_transform"])
        path_bet_mask = str(c.PROJECT_ROOT / row["bet_mask"])
        path_ref_t1 = str(c.PROJECT_ROOT / row["t1"])
        
        file_out_image = dir_images / f"{id_tag}_{sub_name}_0000.nii.gz"

        
        flair = ants.image_read(str(image_path))
        t1 = ants.image_read(path_ref_t1)
        bet_mask = ants.image_read(path_bet_mask)

        
        flair_reg = ants.apply_transforms(fixed=t1, moving=flair,
                                          transformlist=[path_transform_mat],
                                          interpolator="bSpline",)

        
        stripped_flair = flair_reg * bet_mask

     
        ants.image_write(stripped_flair, str(file_out_image))
        print(f"Processed {sub_name} -> {file_out_image.name}")

# This function was created by Gemini
def create_dataset_json(dir_dataset, subject_metadata = None, num_train = None) -> None:
    if num_train is None:
        df_subject = pd.read_csv(subject_metadata, sep=",")
        num_train = len(df_subject)
    
    
    dataset_info = {
        "channel_names": {
            "0": "FLAIR"
        },
        "labels": {
            "background": 0,
            "FCD_lesion": 1
        },
        "numTraining": num_train, 
        "file_ending": ".nii.gz",
        "overwrite_image_reader_writer": "NibabelIOWithHeader"
    }
    
    with open(dir_dataset / "dataset.json", 'w') as f:
        json.dump(dataset_info, f, indent=4)
        
        
def create_split_json(dir_dataset: str|Path, subject_metadata: str|Path = None) -> None:
    """Creates a JSON file defining the splits we want applied at training of nnUNetv2.
    
    The same splits are introduced as were defined during SAM2-UNet training.

    Parameters
    ----------
    dir_dataset : str | Path
        Path to the nnUNetv2 dataset 
    subject_metadata : str | Path, optional
        Path to subject metadata file, by default None
    """
    dir_dataset = Path(dir_dataset)
    dir_train = dir_dataset / "imagesTr"
    df_subject = pd.read_csv(subject_metadata, sep=",")
    id_file_id_mapper = {int(p.stem.split("-")[1].split("_")[0]): "_".join(p.stem.split("_")[:-1])  for p in dir_train.iterdir() if p.is_file()}
    print(id_file_id_mapper)

    splits = []
    groups = ["group","group_1","group_2","group_3","group_4"]
    
    for group in groups:
        
        df_train = df_subject[df_subject[group] == "train"] 
        df_val = df_subject[df_subject[group] == "val"]
        
        
        ids_train = sorted(df_train["subject_id"].map(id_file_id_mapper).to_list())
        ids_val = sorted(df_val["subject_id"].map(id_file_id_mapper).to_list())
        
        split = {
            "train":ids_train,
            "val": ids_val
        }
        
        splits.append(split)
    
    with open(file=(dir_dataset/"splits_final.json"), mode="w") as f:
        json.dump(splits, f)
    
    
        
def set_up_nnunet_data_organization(root: str|Path = c.DATA_ROOT) -> None:
    """Creates the file organization required by nnUNetv2.
    This function includes organization of both training and test data.
    As well as creation as all required JSON files.

    Parameters
    ----------
    root : str | Path, optional
        Path of the central data folder, by default c.DATA_ROOT
    """
    
    root = Path(root)
    dir_nnunet_raw = root / "nnUNet_raw"  
    dir_dataset = dir_nnunet_raw / "Dataset001_FCD"
    
    dir_dataset.mkdir(parents=True, exist_ok=True)
    
    organize_data_train(c.DIR_DATA_UNPROCESSED, dir_dataset, id_tag="train")
    organize_data_test(c.DIR_DATA_EVAL_IDEAS_UNPROCESSED,  dir_dataset, c.PATH_METADATA_SUBJECTS_EVAL)
    create_dataset_json(dir_dataset=dir_dataset, subject_metadata=c.PATH_METADATA_SUBJECTS)
    create_split_json(dir_dataset, c.PATH_METADATA_SUBJECTS)
    
        
        
        
if __name__ == "__main__":
    set_up_nnunet_data_organization()