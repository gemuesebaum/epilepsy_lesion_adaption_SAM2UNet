"""
Author: Paul Korte
"""
from torch.utils.data import Dataset
from torch import Tensor
import torch
import pandas as pd
from pathlib import Path
import nibabel as nib
from nibabel import Nifti1Image
import numpy as np
from numpy.typing import NDArray
from monai.transforms import (
    Compose, RandFlipd, RandAffined, ToTensorD, 
    ResizeWithPadOrCropd, RepeatChanneld, Rand2DElasticd, RandGaussianNoised, RandScaleIntensityd, RandBiasFieldd,
    ToTensor, ResizeWithPadOrCrop, RandGaussianSmoothd, MapTransform, RandAdjustContrastd,
    RandSimulateLowResolutiond, OneOf, RandCoarseShuffled, SomeOf, Identity
)
import matplotlib.pyplot as plt 
from pandas import DataFrame, Series
import epilepsy_lesion_adaption_sam2unet.general.constants as c


class SliceWiseZNormFromVolumeD(MapTransform):
    def __init__(
        self,
        keys,
        mean_key: str = "mean",
        std_key: str = "std",
        bet_mask_key = "bet_mask",
        eps: float = 1e-8,
        allow_missing_keys: bool = False,
    ):
        super().__init__(keys, allow_missing_keys)
        self.mean_key = mean_key
        self.std_key = std_key
        self.bet_mask_key = bet_mask_key
        self.eps = eps

    def __call__(self, data: dict[str, torch.Tensor]):
        d = dict(data)
        
        mean = d[self.mean_key]
        std = d[self.std_key]
        mask = d[self.bet_mask_key]

        # Apply normalization
        for key in self.keys:
            d[key][mask] = (d[key][mask] - mean) / (std + self.eps)
            d[key][~mask] = 0

        return d
    
class SliceWiseZNormD(MapTransform):
    def __init__(
        self,
        keys,
        mean_key: str = "mean",
        std_key: str = "std",
        bet_mask_key = "bet_mask",
        eps: float = 1e-8,
        allow_missing_keys: bool = False,
    ):
        super().__init__(keys, allow_missing_keys)
        self.mean_key = mean_key
        self.std_key = std_key
        self.bet_mask_key = bet_mask_key
        self.eps = eps

    def __call__(self, data: dict[str, torch.Tensor]):
        d = dict(data)
        
        mask = d[self.bet_mask_key]

        # Apply normalization
        for key in self.keys:
            # We don't need to re-assign d[key] to img, just update inplace or reassign
            mean = d[key][mask].mean()
            std = d[key][mask].std()
            
            d[key][mask] = (d[key][mask] - mean) / (std + self.eps)
            d[key][~mask] = 0

        return d


transform_train = Compose([
    
    SliceWiseZNormFromVolumeD(["slice"]),
    ResizeWithPadOrCropd(keys=["slice", "mask"], spatial_size=(c.TARGET_SIZE, c.TARGET_SIZE),),
    
    OneOf([
       
        Rand2DElasticd(
            keys=["slice", "mask"],
            spacing=(20, 20),
            magnitude_range=(0.0, 3.0), 
            prob=1.0,                 
            rotate_range=np.pi/2,
            scale_range=0.3,
            translate_range=(10,10),
            mode=("bilinear", "nearest"),
            padding_mode="zeros",
        ),
        
        RandAffined(
            keys=["slice", "mask"],
            prob=1.0,
            rotate_range=np.pi/2,
            scale_range=0.2,
            translate_range=(10,10),
            mode=["bilinear", "nearest"],
            padding_mode="zeros",
        ),
        
        Identity()  
        
    ], weights=[0.6, 0.2, 0.2]),
    
    RandFlipd(keys=["slice", "mask"], prob=0.5, spatial_axis=0),
    RandFlipd(keys=["slice", "mask"], prob=0.5, spatial_axis=1),
    

    SomeOf([
        RandGaussianNoised(keys=["slice"], prob=1.0, mean=0.0, std=0.1),
        RandGaussianSmoothd(keys=["slice"], prob=1.0, sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0)),
        RandSimulateLowResolutiond(keys=["slice"],prob=1.0,zoom_range=(0.80, 1.0),upsample_mode="bilinear"),
        Identity()  
    ], weights=[0.15, 0.15, 0.15, 0.65], num_transforms=(1,2)),
    
    SomeOf([
        RandScaleIntensityd(keys=["slice"], prob=1.0, factors=(0.75, 1.25)),
        RandBiasFieldd(keys=["slice"], coeff_range=(0.0, 0.1), prob=1.0),
        Identity()  
    ], weights=[0.15,0.15,0.7], num_transforms=(1,2)),
    
    
    OneOf([
        RandAdjustContrastd(keys=["slice"], prob=1.0, gamma=(0.5, 1.5),invert_image=False),
        RandAdjustContrastd(keys=["slice"], prob=1.0, gamma=(0.5, 1.5), invert_image=True, retain_stats=True),
        RandAdjustContrastd(keys=["slice"], prob=1.0, gamma=(0.5, 1.5), invert_image=False, retain_stats=True),
        Identity()  
    ], weights=[0.15,0.15,0.15,0.55]),
    
    RandCoarseShuffled(
            keys=["slice"],          
            holes=3,                 
            spatial_size=(8, 8),
            max_holes=8,
            max_spatial_size=(24,24),
            prob=0.2,
    ),

    RepeatChanneld(["slice"], 3),
    ToTensorD(keys=["slice", "mask"], dtype=torch.float32),
])


transform_train_25_d = Compose([
    
    
    SliceWiseZNormFromVolumeD(["slice"]),
    ResizeWithPadOrCropd(keys=["slice", "mask"], spatial_size=(c.TARGET_SIZE, c.TARGET_SIZE),),
    
   
    OneOf([
       
        Rand2DElasticd(
            keys=["slice", "mask"],
            spacing=(20, 20),
            magnitude_range=(0.0, 3.0), 
            prob=1.0,                 
            rotate_range=np.pi/2,
            scale_range=0.3,
            translate_range=(10,10),
            mode=("bilinear", "nearest"),
            padding_mode="zeros",
        ),
        
        RandAffined(
            keys=["slice", "mask"],
            prob=1.0,
            rotate_range=np.pi/2,
            scale_range=0.2,
            translate_range=(10,10),
            mode=["bilinear", "nearest"],
            padding_mode="zeros",
        ),
        
        Identity()  
        
    ], weights=[0.6, 0.2, 0.2]),

    RandFlipd(keys=["slice", "mask"], prob=0.5, spatial_axis=0),
    RandFlipd(keys=["slice", "mask"], prob=0.5, spatial_axis=1),
    

    SomeOf([
        RandGaussianNoised(keys=["slice"], prob=1.0, mean=0.0, std=0.1),
        RandGaussianSmoothd(keys=["slice"], prob=1.0, sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0)),
        RandSimulateLowResolutiond(keys=["slice"],prob=1.0,zoom_range=(0.80, 1.0),upsample_mode="bilinear"),
        Identity()  
    ], weights=[0.15, 0.15, 0.15, 0.65], num_transforms=(1,2)),
    
    SomeOf([
        RandScaleIntensityd(keys=["slice"], prob=1.0, factors=(0.75, 1.25)),
        RandBiasFieldd(keys=["slice"], coeff_range=(0.0, 0.1), prob=1.0),
        Identity()  
    ], weights=[0.15,0.15,0.7], num_transforms=(1,2)),
    
    
    OneOf([
        RandAdjustContrastd(keys=["slice"], prob=1.0, gamma=(0.5, 1.5),invert_image=False),
        RandAdjustContrastd(keys=["slice"], prob=1.0, gamma=(0.5, 1.5), invert_image=True, retain_stats=True),
        RandAdjustContrastd(keys=["slice"], prob=1.0, gamma=(0.5, 1.5), invert_image=False, retain_stats=True),
        Identity()  
    ], weights=[0.15,0.15,0.15,0.55]),
    
    RandCoarseShuffled(
            keys=["slice"],          
            holes=3,                 
            spatial_size=(8, 8),
            max_holes=8,
            max_spatial_size=(24,24),
            prob=0.2,
    ),

    ToTensorD(keys=["slice", "mask"], dtype=torch.float32),
])


    
# Dataset where the slcs a read from disk 
"""
class MRIDatasetTrain(Dataset):
    def __init__(
        self,
        slc_wise_metadata: Path|str,      
        subject_wise_metadata: Path|str,
        axes: tuple|list,
        modality,
        min_pixel,
        transform: Compose
        ) -> None:
        
        df_slc = pd.read_csv(slc_wise_metadata)
        df_subject = pd.read_csv(subject_wise_metadata)
        
        if isinstance(axes, int):
            axes = (axes,)
            
        axes = set(axes)

        df_subject = df_subject[df_subject["group"] == "train"]
        ids_train = set(df_subject["subject_id"])

        
        mask = df_slc["axis"].isin(axes) & df_slc["subject_id"].isin(ids_train)
        df_slc = df_slc.loc[mask]
        

        
        df_slc_t1 = df_slc.copy()
        df_slc_t1["img_type"] = "t1"
        
        df_slc_flair = df_slc.copy()
        df_slc_flair["img_type"] = "flair"
        
        
        self.df_slc = pd.concat([df_slc_t1, df_slc_flair])
        self.subject_dict = df_subject.set_index("subject_id").to_dict(orient="index")
        
        self.transform = transform
        

        
    def __len__(self) -> int:
        return len(self.df_slc)
    
    def __getitem__(self, index):
        
        item = self.df_slc.iloc[index]
        slc_index = item["slc_index"]
        axis = item["axis"]
        
        subject = self.subject_dict[item["subject_id"]]

        img: Nifti1Image = nib.load(subject[item["img_type"]])
        slc = self.extract_slc(img, slc, axis, np.float32)

        if subject["has_mask"] and item["roi_present"]:

            img_mask: Nifti1Image = nib.load(subject["mask"])
            mask = self.extract_slc(img_mask, slc_index, axis, np.float32)
                
        else:
            mask = np.zeros(slc.shape, dtype=np.int8)
            
    
       
        data = {"slc": slc, "mask": mask}
        data_transformed = self.transform(data)
        return data_transformed["slc"], data_transformed["mask"]
    

    
    def extract_slc(self, arr, slc_index, axis, dtype=np.float32):
        if axis == 0:
            return arr[slc_index,:,:].astype(dtype)
        elif axis == 1:
            return arr[:,slc_index,:].astype(dtype)
        elif axis == 2:
            return arr[:,:,slc_index].astype(dtype)
        else:
            raise ValueError("Axis column must be in range [0,2]")
        
    def get_oversampling_weights(self, target_proportion_class_roi, target_proportion_class_not_roi) -> None:
         
        n_total_slcs = len(self.df_slc)
        n_slcs_not_roi: int = len(self.df_slc[self.df_slc["roi_present"] == 0])
        n_slcs_roi: int = len(self.df_slc) - n_slcs_not_roi
        
        proportion_roi = n_slcs_roi / n_total_slcs
        proportion_not_roi = n_slcs_not_roi / n_total_slcs
        
        
        weight_roi = target_proportion_class_roi / proportion_roi
        weight_not_roi = target_proportion_class_not_roi / proportion_not_roi
        
        weights: Series = np.where(self.df_slc["roi_present"] == 1, weight_roi, weight_not_roi)
        
        return weights
"""     


# Dataset where all images and masks are loaded into RAM
class MRIDatasetTrainRAM(Dataset):
    def __init__(
        self,
        slc_wise_metadata: Path|str,
        subject_wise_metadata: Path|str,
        axes: tuple|list,
        modalities=("t1","flair"),
        roi_only = False,
        transform: Compose = transform_train,
        root=c.PROJECT_ROOT,
        train_on_all = False,
        group_col_name = "group") -> None:
        self.root = Path(root)
        
        # Loading of the two summary .csv files  
        df_slc = pd.read_csv(slc_wise_metadata)
        df_subject = pd.read_csv(subject_wise_metadata)

        # Next all entries will be filtered ou that are not part of training
        # The variable "axes" carries all axes along which slcs are considered for training
        if isinstance(axes, int):
            axes = (axes,)
        axes = set(axes)
        
        
        if train_on_all:
            df_subject[group_col_name] = "train"

        # Only subjects that where randomly selected for the training dataset are considered
        df_subject = df_subject[df_subject[group_col_name] == "train"]
        ids_train = set(df_subject["subject_id"])

        # We only leave in slcs that are along one of the considered axes and is in the training dataset
        mask = df_slc["axis"].isin(axes) & df_slc["subject_id"].isin(ids_train) & df_slc["contains_brain"] == True
        
        df_slc = df_slc.loc[mask]

        if isinstance(modalities, str):
            modalities: tuple[str] = (modalities,)
            
        
        if not any(mod in modalities for mod in ("t1", "flair")):
            raise ValueError(f"modalities argument expects a tuple containing either 't1' or 'flair' or both, but you passed: {modalities}")
        if "t1" in modalities:
            df_slc_t1 = df_slc.copy()
            df_slc_t1["img_type"] = "t1"
        
        if "flair" in modalities:
            df_slc_flair = df_slc.copy()
            df_slc_flair["img_type"] = "flair"
        
        # This dataframe now contains metadata of each slc considered in training:
        # subject_id, the axis of the slc, the index of the slc and whether this is a slc of the t1 or flair image
        # This information can now be used to easily index the correct array after loading the data
        if all(mod in modalities for mod in ("t1", "flair")):
            self.df_slc = pd.concat([df_slc_t1, df_slc_flair])
        elif "t1" in modalities:
            self.df_slc = df_slc_t1
        else:
            self.df_slc = df_slc_flair
            
        
        if roi_only:
            self.df_slc = self.df_slc[self.df_slc["roi_present"] == 1]
            
        self.df_slc = self.df_slc.reset_index(drop=True)
        
        # This dataframe contains general subject wise information
        # Whether the subject has a lesion/mask or not and the storage location of each image and mask
        self.df_subject = df_subject.reset_index(drop=True)
        self.data = self.load_data()
        
        self.transform = transform
        
        
    def __len__(self) -> int:
        return len(self.df_slc)
    
    def __getitem__(self, index):
        
        item = self.df_slc.iloc[index]
        slc_index = item["slc_index"]
        axis = item["axis"]
        img_type = item["img_type"]
        subject_id = item["subject_id"]
        metadata = self.df_subject.loc[self.df_subject["subject_id"] == subject_id]

        mean = float(metadata[f"mean_{img_type}"].iloc[0])
        std = float(metadata[f"std_{img_type}"].iloc[0])
        
        subject = self.data[subject_id]
        
        img = subject[img_type]
        bet_arr = subject["bet_mask"]
        
        slc = self.extract_slc(img, slc_index, axis, np.float32)
        slc = slc[np.newaxis,:,:]
        
        bet_mask = self.extract_slc(bet_arr, slc_index, axis, bool)
        bet_mask = bet_mask[np.newaxis,:,:]
        
        
        is_lesion_slc = subject["mask"] is not None

        if is_lesion_slc:
            
            img_mask = subject["mask"]
            mask = self.extract_slc(img_mask, slc_index, axis, np.float32)
            mask = mask[np.newaxis,:,:]
                
        else:
            mask = np.zeros(slc.shape, dtype=np.float32)
                
        
        # Since the model expects 3 channels (RGB), the MRI slc is repeated 3 times
        
        data = {"slice": slc, "mask": mask, "bet_mask": bet_mask, "mean": mean, "std": std}
        
        data_transformed = self.transform(data)
        
        slc: Tensor = data_transformed["slice"]
        mask: Tensor = data_transformed["mask"]
    
        return slc, mask
        
    def extract_slc(self, arr, slc_index, axis, dtype=np.float32):
        if axis == 0:
            return arr[slc_index,:,:].astype(dtype)
        elif axis == 1:
            return arr[:,slc_index,:].astype(dtype)
        elif axis == 2:
            return arr[:,:,slc_index].astype(dtype)
        else:
            raise ValueError("Axis must be 0, 1, or 2")
                
    def load_data(self) -> dict[int, dict[str, np.ndarray|None]]:
        
        data: dict[int, dict[str, np.ndarray|None]] = {}
        for idx, subject in self.df_subject.iterrows():
            
            subject_data = {}
            
            path_t1 = self.root / subject["t1"]
            path_flair = self.root / subject["flair"]
            path_bet_mask = self.root / subject["bet_mask"]
            
            t1: np.ndarray = nib.load(str(path_t1)).get_fdata().astype(np.float32)
            flair: np.ndarray = nib.load(str(path_flair)).get_fdata().astype(np.float32)
            bet_mask: np.ndarray = nib.load(str(path_bet_mask)).get_fdata().astype(bool)
            
            if pd.notna(subject["mask"]) and isinstance(subject["mask"], str):
                path_mask = self.root / subject["mask"]
                mask: np.ndarray = nib.load(str(path_mask)).get_fdata().astype(np.float32)
            else:
                mask = None
                
            subject_data: dict[str, np.ndarray|None] = {
                "t1": t1,
                "flair": flair,
                "bet_mask": bet_mask,
                "mask": mask
            }
            
            data[subject["subject_id"]] = subject_data
        return data

    def get_oversampling_weights(self,target_proportion_class_roi, target_proportion_class_not_roi, min_pixel_roi = 0) -> None:
        
        n_total_slcs = len(self.df_slc)
        
        filter_mask = (self.df_slc["roi_present"] == 1) & (self.df_slc["num_pixels_roi"] >= min_pixel_roi)
        
        
        n_slcs_roi: int = len(self.df_slc.loc[filter_mask])
        n_slcs_not_roi: int = len(self.df_slc) - n_slcs_roi

        proportion_roi = n_slcs_roi / n_total_slcs
        proportion_not_roi = n_slcs_not_roi / n_total_slcs
        
        
        weight_roi = target_proportion_class_roi / proportion_roi
        weight_not_roi = target_proportion_class_not_roi / proportion_not_roi
        
        weights: Series = np.where(filter_mask, weight_roi, weight_not_roi)
        
        return weights
        
        
        
# Currently not in use  
"""
class MRIDatasetEval(Dataset):

    def __init__(
        self,
        subject_wise_metadata: Path|str,
        axes: tuple[int]|list[int] = (0,1,2),
        transform: Compose = transform_train
        ) -> None:
        
        df_subject: pd.DataFrame = pd.read_csv(subject_wise_metadata)
        df_subject = df_subject[df_subject["group"] == "val"]
        
        self.df_subject: pd.DataFrame = df_subject
        self.axes: tuple[int] | list[int] = axes
        
        
    def __len__(self):
        return len(self.df_subject)
    
    def __getitem__(self, index):
        
        item = self.df_subject.iloc[index]
        
        t1: NDArray = nib.load(item["t1"]).get_fdata().astype(np.float32)
        flair: NDArray = nib.load(item["flair"]).get_fdata().astype(np.float32)
        
        if item["has_mask"] and pd.notna(item["mask"]):
            
            mask: NDArray = nib.load(item["mask"]).get_fdata().astype(np.float32)
            
        else:
            mask = np.zeros(t1.shape, dtype=np.float32)
            
        
        # The data is prepared for easier inference
        # Since the model expect 3 channels (RGB), the slcs must be repeated along the axis used for inference
        # Since we might train the model with slcs from each axis, the user can optionally choose to create
        # reordered arrays that are repeated 3 times along the dimensions chosen
        # No matter the dimension chosen, the slcs are always indexed the same manner through reordering of the axes
        
        data: dict[str, dict[str, ]] = {"t1":{}, "flair":{}, "mask":{}}
        
        for ax in self.axes:
            data["t1"][ax] = self.slc_repeat(img=t1, axis=ax, repetition=3)
            data["flair"][ax] = self.slc_repeat(img=flair, axis=ax, repetition=3)
            data["mask"][ax] = np.moveaxis(a=mask, source=ax, destination=0)
            
        # Using data["flair"][2][0] -> you access the first slc of the flair image of the subject that is repeated along the third dimension 
        
        return data
            
            
    def slc_repeat(self, img: NDArray, axis: int):
        
        img = np.moveaxis(a=img, source=axis, destination=0)
        
        img = img[:, None,:,:]
        img = np.repeat(img, repeats=3, axis=1)
        
        return img    
"""


class MRIDatasetTrainRAM25D(MRIDatasetTrainRAM):
    def __init__(
        self,
        slc_wise_metadata: Path|str,
        subject_wise_metadata: Path|str,
        axes: tuple|list,
        modalities=("t1","flair"),
        roi_only = False,
        transform: Compose = transform_train_25_d,
        root=c.PROJECT_ROOT,
        train_on_all = False,
        stack_size = 3,
        group_col_name = "group"
        ) -> None:
        
        super().__init__(slc_wise_metadata=slc_wise_metadata,
                         subject_wise_metadata=subject_wise_metadata,
                         axes=axes,
                         modalities=modalities,
                         roi_only=roi_only,
                         transform=transform,
                         root=root,
                         train_on_all=train_on_all,
                         group_col_name=group_col_name)
        self.stack_size = stack_size

    def extract_slc_2_5d(self, arr, slc_index, axis, dtype=np.float32):
        
        half_stack = self.stack_size // 2
        
        indices = np.arange(slc_index - half_stack, slc_index + half_stack + 1)

        max_idx = arr.shape[axis] - 1
        indices = np.clip(indices, 0, max_idx)
        
        if axis == 0:
            stack = arr[indices, :, :]
        elif axis == 1:
            stack = arr[:, indices, :]
            stack = np.transpose(stack, (1, 0, 2)) 
        elif axis == 2:
            stack = arr[:, :, indices]
            stack = np.transpose(stack, (2, 0, 1)) 
        else:
            raise ValueError("Axis must be 0, 1, or 2")
            
        return stack.astype(dtype)

    def __getitem__(self, index):
        item = self.df_slc.iloc[index]
        slc_index = item["slc_index"]
        axis = item["axis"]
        img_type = item["img_type"]
        subject_id = item["subject_id"]
        
        metadata = self.df_subject.loc[self.df_subject["subject_id"] == subject_id]
        mean = float(metadata[f"mean_{img_type}"].iloc[0])
        std = float(metadata[f"std_{img_type}"].iloc[0])
        
        subject = self.data[subject_id]
        img = subject[img_type]
        
    
        slc_stack = self.extract_slc_2_5d(img, slc_index, axis, np.float32)
    
        bet_mask_stack = self.extract_slc_2_5d(subject["bet_mask"], slc_index, axis, bool)
        

        if subject["mask"] is not None:
            mask = self.extract_slc(subject["mask"], slc_index, axis, np.float32)
        else:
            mask = np.zeros(slc_stack.shape[1:], dtype=np.float32)
        
        mask = mask[np.newaxis, :, :]

        data = {
            "slice": slc_stack,      
            "mask": mask,             
            "bet_mask": bet_mask_stack, 
            "mean": mean, 
            "std": std
        }
        
        data_transformed = self.transform(data)
        
        return data_transformed["slice"], data_transformed["mask"]


    
    

transform_eval_img = Compose([
        SliceWiseZNormFromVolumeD(["slice"]),
        ResizeWithPadOrCropd(keys=["slice"], spatial_size=(c.TARGET_SIZE, c.TARGET_SIZE)),
        RepeatChanneld(["slice"], 3),
        ToTensorD(keys=["slice"], dtype=torch.float32),
])

transform_eval_mask = Compose([
        ResizeWithPadOrCrop(spatial_size=(c.TARGET_SIZE, c.TARGET_SIZE)),
        ToTensor(dtype=torch.float32),
])


transform_eval_img_25d = Compose([
    SliceWiseZNormFromVolumeD(["slice", "bet_mask"]), 
    ResizeWithPadOrCropd(keys=["slice", "bet_mask"], spatial_size=(c.TARGET_SIZE, c.TARGET_SIZE)),
    ToTensorD(keys=["slice", "bet_mask"], dtype=torch.float32),
])

transform_eval_mask_25d = transform_eval_mask
        
        
class MRIDatasetEvalRAM(Dataset):

    def __init__(
        self,
        slc_wise_metadata: Path|str,
        subject_wise_metadata: Path|str,
        axes: tuple[int]|list[int] = (0,1,2),
        modalities=("t1", "flair"),
        group_col_name = "group",
        transform_img = transform_eval_img,
        transform_mask = transform_eval_mask
        ) -> None:
        
        # Loading of the two summary .csv files  
        df_slc = pd.read_csv(slc_wise_metadata)
        df_subject = pd.read_csv(subject_wise_metadata)
       
        # Next all entries will be filtered out that are not part of validation
        # The variable "axes" carries all axes along which slcs are considered for validation
        if isinstance(axes, int):
            axes = (axes,)
        axes = set(axes)

        # Only subjects that where randomly selected for validation are considered
        df_subject = df_subject[df_subject[group_col_name] == "val"]
        ids_val = set(df_subject["subject_id"])

        # We only leave in slcs that are along one of the considered axes and is in the validation dataset
        mask = df_slc["axis"].isin(axes) & df_slc["subject_id"].isin(ids_val) & df_slc["contains_brain"] == True
        df_slc = df_slc.loc[mask]
        
        
        if isinstance(modalities, str):
            modalities: tuple[str] = (modalities,)
            
        
        # Since for each subject both t1 and flair images exists, the filtered dataframe is taken twice
        if not any(mod in modalities for mod in ("t1", "flair")):
            raise ValueError(f"modalities argument expects a tuple containing either 't1' or 'flair' or both, but you passed: {modalities}")
        if "t1" in modalities:
            df_slc_t1 = df_slc.copy()
            df_slc_t1["img_type"] = "t1"
        
        if "flair" in modalities:
            df_slc_flair = df_slc.copy()
            df_slc_flair["img_type"] = "flair"


        
        # This dataframe now contains metadata of each slc considered in validation:
        # subject_id, the axis of the slc, the index of the slc and whether this is a slc of the t1 or flair image
        # This information can now be used to easily index the correct array after loading the data
        
        if all(mod in modalities for mod in ("t1", "flair")):
            self.df_slc = pd.concat([df_slc_t1, df_slc_flair])
        elif "t1" in modalities:
            self.df_slc = df_slc_t1
        else:
            self.df_slc = df_slc_flair
        
        self.df_slc = self.df_slc.reset_index(drop=True)
        
        
        # This dataframe contains general subject wise information
        # Whether the subject has a lesion/mask or not and the storage location of each image and mask
        self.df_subject = df_subject.reset_index(drop=True)
        
        
        self.axes: tuple[int] | list[int] = axes
        
        self.transform_img = transform_img
        self.transform_mask = transform_mask
        
        self.subjects = {self.df_subject.iloc[i]["subject_id"]: self.load_subject(i) for i in range(len(self.df_subject))}
        self.category_int_encoder = {"t1": 0, "flair": 1}
        
    def __len__(self):
        return len(self.df_slc)
    
    def __getitem__(self, index):
        item = self.df_slc.iloc[index]
        subject_id = item["subject_id"]
        axis = item["axis"]
        slc_idx = item["slc_index"]
        num_pix = item["num_pixels_roi"]
        img_type = item["img_type"]
        
        
        slc = self.subjects[subject_id][img_type][axis][slc_idx]
        mask = self.subjects[subject_id]["mask"][axis][slc_idx]
        
        return slc, mask, subject_id, axis, self.category_int_encoder[img_type], num_pix
    
    def load_subject(self, index):
        item = self.df_subject.iloc[index]
        
        mean_t1 = item["mean_t1"]
        std_t1 = item["std_t1"]
        mean_flair = item["mean_flair"]
        std_flair = item["std_flair"]
        
        t1: NDArray = nib.load(item["t1"]).get_fdata().astype(np.float32)
        flair: NDArray = nib.load(item["flair"]).get_fdata().astype(np.float32)
        bet_mask: NDArray = nib.load(item["bet_mask"]).get_fdata().astype(bool)
        
        if item["has_mask"] and pd.notna(item["mask"]):
            
            mask: NDArray = nib.load(item["mask"]).get_fdata().astype(np.float32)
            
        else:
            mask = np.zeros(t1.shape, dtype=np.float32)
            
        
        # The data is prepared for easier inference
        # Since the model expect 3 channels (RGB), the slices must be repeated along the axis used for inference
        # Since we might train the model with slices from each axis, the user can optionally choose to create
        # reordered arrays that are repeated 3 times along the dimensions chosen
        # No matter the dimension chosen, the slices are always indexed in the same manner through reordering of the axes
        
        data: dict[str, dict[str, ]] = {"t1":{}, "flair":{}, "mask":{}}
        
        for ax in self.axes:
            data["t1"][ax] = self.img_reorder_transform(img=t1, axis=ax, mean=mean_t1, std=std_t1, bet_mask=bet_mask)
            data["flair"][ax] = self.img_reorder_transform(img=flair, axis=ax, mean=mean_flair, std=std_flair, bet_mask=bet_mask)
            data["mask"][ax] = self.img_reorder_transform(img=mask, axis=ax, is_mask=True)
            
        # Using data["flair"][2][0] -> you access the first slc of the flair image of the subject that is repeated along the third dimension 
        
        return data
    
    
    def img_reorder_transform(self,
                              img: NDArray,
                              axis: int,
                              mean=None,
                              std=None,
                              bet_mask=None,
                              is_mask: bool = False):
        
        transform: Compose = self.transform_mask if is_mask else self.transform_img
        
        img = np.moveaxis(a=img, source=axis, destination=0)
        
        if not is_mask:
            bet_mask = np.moveaxis(a=bet_mask, source=axis, destination=0)
        
        
        slices = []
        
        for i in range(img.shape[0]):
            
            slc: NDArray = img[i,:,:]
            #slc = self.canonicalize_slice(slc, axis=axis)
            slc = slc[np.newaxis,:,:]
           
            if not is_mask:
                
                mask: NDArray = bet_mask[i,:,:]
                mask = mask[np.newaxis,:,:]
                
                data_dict = {
                "slice": slc,  
                "bet_mask": mask,
                "mean": mean,
                "std": std
                }
                
                data_transformed = transform(data_dict)
                slc = data_transformed["slice"]
            else: 
                slc: Tensor = transform(slc)
                
            slices.append(slc)
    
        img_transformed = torch.stack(slices)
        
        return img_transformed
    
    
    
class MRIDatasetEvalRAM25D(MRIDatasetEvalRAM):

    def __init__(
        self,
        slc_wise_metadata: Path|str,
        subject_wise_metadata: Path|str,
        axes: tuple[int]|list[int] = (0,1,2),
        modalities=("t1", "flair"),
        stack_size = 3,
        group_col_name = "group"
        ) -> None:

        super().__init__(slc_wise_metadata=slc_wise_metadata,
                         subject_wise_metadata=subject_wise_metadata,
                         axes=axes,
                         modalities=modalities,
                         group_col_name=group_col_name)
        
        self.stac_size = stack_size
        

    def load_subject(self, index):
        item = self.df_subject.iloc[index]
        mean_t1, std_t1 = item["mean_t1"], item["std_t1"]
        mean_flair, std_flair = item["mean_flair"], item["std_flair"]
        
        t1 = nib.load(item["t1"]).get_fdata().astype(np.float32)
        flair = nib.load(item["flair"]).get_fdata().astype(np.float32)
        bet_mask = nib.load(item["bet_mask"]).get_fdata().astype(bool)
        
        mask = nib.load(item["mask"]).get_fdata().astype(np.float32) if item["has_mask"] and pd.notna(item["mask"]) else np.zeros(t1.shape, dtype=np.float32)
        
        data: dict = {"t1":{}, "flair":{}, "mask":{}}
        for ax in self.axes:
            # We now pass stack_size to the reorder transform
            data["t1"][ax] = self.img_reorder_transform(img=t1, axis=ax, mean=mean_t1, std=std_t1, bet_mask=bet_mask)
            data["flair"][ax] = self.img_reorder_transform(img=flair, axis=ax, mean=mean_flair, std=std_flair, bet_mask=bet_mask)
            data["mask"][ax] = self.img_reorder_transform(img=mask, axis=ax, is_mask=True)
            
        return data

    def img_reorder_transform(self, img, axis, mean=None, std=None, bet_mask=None, is_mask=False):
        transform = self.transform_mask if is_mask else self.transform_img
        
        # Move targeted axis to the front so we can iterate through slices easily
        img = np.moveaxis(a=img, source=axis, destination=0)
        if not is_mask:
            bet_mask = np.moveaxis(a=bet_mask, source=axis, destination=0)
        
        slices = []
        half_stack = self.stack_size // 2

        for i in range(img.shape[0]):
            if not is_mask:
           
                indices = np.arange(i - half_stack, i + half_stack + 1)
                indices = np.clip(indices, 0, img.shape[0] - 1)
                
          
                slc_stack = img[indices, :, :]
                bet_stack = bet_mask[indices, :, :]
                
                data_dict = {
                    "slice": slc_stack,  
                    "bet_mask": bet_stack.astype(bool),
                    "mean": mean,
                    "std": std
                }
                data_transformed = transform(data_dict)
                final_tensor = data_transformed["slice"]
            else:
            
                slc = img[i, :, :][np.newaxis, :, :]
                final_tensor = transform(slc)
                
            slices.append(final_tensor)
    
        return torch.stack(slices)
    
    
if __name__ == "__main__":
    slc_wise_metadata = "/home/paul-/epilepsy_lesion_adaption_sam2unet/Data/test/summary_slc_metadata.csv"
    subject_wise_metadata = "/home/paul-/epilepsy_lesion_adaption_sam2unet/Data/test/summary_subject_metadata.csv"

    dataset = MRIDatasetEvalRAM25D(slc_wise_metadata, subject_wise_metadata,(2), )
    
    
    #w = dataset.get_oversampling_weights(0.5,0.5)
    #print(w)
    #print(len(w))    

    print(len(dataset))
    print("Loader")
    
    # (340, 365)
    for i in range(340, 365):
        #sl, ma, subject_id, axis, category_int_encoder, num_pix
        out = dataset[i] 
        slc, mask = out[0], out[1]
        print(slc.shape)
        print(mask.shape) 
        
        sl = slc[0]
        ma = mask[0]
        sl1 = slc[1]
        sl2 = slc[2]


        print(i, ma.sum())
        print(sl.shape)

        plt.imshow(sl, cmap="gray")
        plt.savefig(f"debug_slice_{i}.png")
        plt.close()
        
        plt.imshow(sl1, cmap="gray")
        plt.savefig(f"debug_slice_{i}_1.png")
        plt.close()
        
        plt.imshow(ma, cmap="gray")
        plt.savefig(f"debug_mask_{i}.png")
        plt.close()
        
        plt.imshow(sl2, cmap="gray")
        plt.savefig(f"debug_slice_{i}_2.png")
        plt.close()

    
   
        

    
    
        
            
        

    
    
    