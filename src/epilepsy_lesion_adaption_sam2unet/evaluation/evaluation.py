"""
Author: Paul Korte
"""


import torch
from torch import Tensor
import monai

from monai.transforms import Compose, ResizeWithPadOrCropd, RepeatChanneld, ToTensorD, ResizeWithPadOrCrop, ToTensor
import numpy as np
from numpy.typing import NDArray
import nibabel as nib
from pathlib import Path
import pandas as pd
from skimage.morphology import remove_small_objects, ball, binary_closing
from scipy.ndimage import label, center_of_mass, binary_closing, binary_fill_holes
import epilepsy_lesion_adaption_sam2unet.general.constants as c
from epilepsy_lesion_adaption_sam2unet.model.SAM2UNet import SAM2UNet
from epilepsy_lesion_adaption_sam2unet.training.dataset import SliceWiseZNormFromVolumeD
import logging
import sys
from datetime import datetime
from collections import defaultdict
from typing import Iterable
from scipy import stats
import epilepsy_lesion_adaption_sam2unet.general.constants as c
from typing import Literal
import torch.nn.functional as F



# The logging function/s and the logging commands where created by
# claude after creation of the classes for debugging purposes and
# to monitor evaluation



class Inference: 
    """
    This class is used to perform inference. It has several inferece modi:
    
    - single view inference where a single model is used that is trained on one slice axis
    - multiview inference, where three models, each trained on another slice axis and predictions are aggregated
      to produce a single prediction
    - multiview ensemble infernece, where you can aggregate multiple multiview ensembles to a single prediction
    
    """
    
    def __init__(self,
                mode_inference: Literal["single_view_inference", "multi_view_inference", "multi_view_ensemble_inference"]="single_view_inference",
                mode_slice: Literal["2D", "2.5D"] = "2D",
                mode_aggregation = "mean",
                threshold = 0.5,
                device = None,
                ):
        self.mode_inference = mode_inference
        self.mode_slice = mode_slice
        self.threshold = threshold
        self.mode_aggregation = mode_aggregation
        
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        
        
        # This constant must be larger than the largest dimension in the MRI dataset
        # For the multiview to function properly
        self.MAX_PAD = 280  
        
        self.transform_img_2d = Compose([
            SliceWiseZNormFromVolumeD(["slice"]),
            ResizeWithPadOrCropd(keys=["slice"], spatial_size=(c.TARGET_SIZE, c.TARGET_SIZE)),
            RepeatChanneld(["slice"], 3),
            ToTensorD(keys=["slice"], dtype=torch.float32),
        ])

        self.transform_img_25d = Compose([
            SliceWiseZNormFromVolumeD(["slice"]),
            ResizeWithPadOrCropd(keys=["slice"], spatial_size=(c.TARGET_SIZE, c.TARGET_SIZE)),
            ToTensorD(keys=["slice"], dtype=torch.float32),
        ])

        # Mask transform is the same for both modes
        self.transform_mask = Compose([
            ResizeWithPadOrCrop(spatial_size=(c.TARGET_SIZE, c.TARGET_SIZE)),
            ToTensor(dtype=torch.float32),
        ])

    
    def _load_model(self, model: SAM2UNet, path: Path|str, device = None) -> SAM2UNet:
        """
        Loads a previously stored checkpoint of the SAM2-UNet model.
        """
        if device is None:
            device = self.device
        
        checkpoint = torch.load(path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        return model.to(device)
    
    def predict(self,
                mode_inference: Literal["single_view_inference", "multi_view_inference", "multi_view_ensemble_inference"]=None,
                mode_slice: Literal["2D", "2.5D"] = "2D",
                path_model_single_view: str|Path = None,
                paths_model_multi_view: Iterable[str|Path] = None,
                paths_model_multi_view_ensemble: Iterable[tuple[str|Path]] = None,
                vol_flair = None,
                bet_mask = None,
                axis=None,
                axes=None,
                threshold = None,
                mean = None,
                std = None,
                mode_aggregation = None,
                
                ) -> NDArray:
        """
        This method is the central method to call to perform inference with the SAM2-UNet model/s.
        You can define different inference modes, as well as different aggregation strategies
        in case an ensemble strategy is used.
        
        
        Parameters
        ----------
        mode_inference : Literal["single_view_inference", "multi_view_inference", "multi_view_ensemble_inference"], optional
            Inference strategy to use. Falls back to "self.mode_inference" when None.
            - "single_view_inference"          : runs inference along a single axis using one model.
            - "multi_view_inference"           : runs inference along multiple axes and aggregates results.
            - "multi_view_ensemble_inference"  : runs an ensemble of models across multiple axes and aggregates results.
        mode_slice : Literal["2D", "2.5D"], optional
            Slicing strategy fed to the underlying inference calls. "2D" processes individual
            slices; "2.5D" stacks neighbouring slices as extra channels. Default "2D".
        path_model_single_view : str or Path, optional
            Path to the saved model weights used by "single_view_inference".
        paths_model_multi_view : Iterable[str or Path], optional
            Ordered collection of model-weight paths, one per axis, used by
            "multi_view_inference".
        paths_model_multi_view_ensemble : Iterable[tuple[str or Path]], optional
            Nested collection where each element is a tuple of model-weight paths for one
            axis, used by "multi_view_ensemble_inference".
        vol_flair : array-like, optional
            3D FLAIR volume to run inference on.
        bet_mask : array-like, optional
            Binary brain-extraction mask with the same spatial dimensions as "vol_flair" object.
            Is used to apply z-normalization to the brain tissue only, while setting background to 0
        axis : int, optional
            Single spatial axis index used by "single_view_inference" (0 = axial,
            1 = coronal, 2 = sagittal).
        axes : Iterable[int], optional
            Ordered axis indices used by multi-view inference modes; must align
            positionally with the supplied model paths.
        threshold : float, optional
            Probability cut-off for binarising the output map. Falls back to
            "self.threshold" when None.
        mean : float or array-like, optional
            Pre-computed mean used for intensity normalisation inside inference.
        std : float or array-like, optional
            Pre-computed standard deviation used for intensity normalisation inside
            inference.
        mode_aggregation : str, optional
            Strategy used to combine per-axis probability maps in multi-view modes
            (e.g. "mean", "majority_vote").

        Returns
        -------
        pred_mask : NDArray
            Binary segmentation mask with the same spatial shape as "vol_flair".
            Values are True/1 where the predicted lesion probability exceeds
            "threshold", after post-processing via "self.mask_postprocessing".

        Raises
        ------
        ValueError
            If "mode_inference" is not one of the three accepted literal values.
        """
        
        if mode_inference is None:
            mode_inference = self.mode_inference
        if mode_slice is None:
            mode_slice  = self.mode_slice 
        
        if threshold is None:
            threshold = self.threshold
        
        # Calls the specific mode chosen
        if mode_inference == "single_view_inference":
            probability_map = self._single_view_inference(path_model=path_model_single_view,
                                                          volume=vol_flair,
                                                          axis=axis,
                                                          mean=mean,
                                                          std=std,
                                                          bet_mask=bet_mask)
        elif mode_inference == "multi_view_inference":
            probability_map =self._multi_view_inference(paths_model=paths_model_multi_view, 
                                                        volume=vol_flair,
                                                        axes=axes,
                                                        mean=mean,
                                                        std=std,
                                                        bet_mask=bet_mask, mode_aggregation=mode_aggregation)
        elif mode_inference == "multi_view_ensemble_inference":
            probability_map =self._multi_view_ensemble_inference(paths_model=paths_model_multi_view_ensemble, 
                                                        volume=vol_flair,
                                                        axes=axes,
                                                        mean=mean,
                                                        std=std,
                                                        bet_mask=bet_mask, mode_aggregation=mode_aggregation)
      
        else:
            raise ValueError(f"Mode: {mode_inference} does not exist")
        
        # Applies the defined threshold and postprocessing before returning the final prediction
        pred_mask: NDArray = (probability_map > threshold)
        pred_mask = self.mask_postprocessing(pred_mask)
        
        return pred_mask
    
        
    def _single_view_inference(self, path_model, volume, axis, mean, std, bet_mask):
        
        model: SAM2UNet = self._load_model(model=SAM2UNet(), path=path_model)
        
        # prepare_volume dispatches 2D vs 2.5D automatically
        prepared_volume   = self.prepare_volume(volume=volume,
                                                        axis=axis,
                                                        mean=mean,
                                                        std=std,
                                                        bet_mask=bet_mask,
                                                        is_mask=False)
        
        probability_map = self.subject_inference(model=model,volume=prepared_volume, axis=axis)
        return probability_map
    
    # Not in use
    """
    def _pad_to_fixed_cube(self, volume: NDArray, bet_mask: NDArray = None):
        transform = ResizeWithPadOrCrop(spatial_size=(self.MAX_PAD, self.MAX_PAD, self.MAX_PAD))
        
        volume_padded = transform(torch.from_numpy(volume).unsqueeze(0)).squeeze(0).numpy()
        
        if bet_mask is not None:
            bet_mask_padded = transform(torch.from_numpy(bet_mask.astype(np.float32)).unsqueeze(0)).squeeze(0).numpy().astype(bool)
            return volume_padded, bet_mask_padded
        
        return volume_padded, None
    
    def _repad_to_cube(self, prob_map: NDArray) -> NDArray:
        transform = ResizeWithPadOrCrop(spatial_size=(self.MAX_PAD, self.MAX_PAD, self.MAX_PAD))
        return transform(torch.from_numpy(prob_map).unsqueeze(0)).squeeze(0).numpy()
    """
    
    
    def _pad_to_cube(self, volume: NDArray, dim: int = None) -> NDArray:
        """
        Pads a numpy NDArray to an isotropic cube
        """
        if dim is None:
            dim = self.MAX_PAD
        transform = ResizeWithPadOrCrop(spatial_size=(dim, dim, dim))
        
        padded_vol = transform(torch.from_numpy(volume).unsqueeze(0))
        cube = padded_vol.squeeze(0).numpy()
        return cube

    def process_mask(self, volume, axis, multi_view=False):
        """
        Applies padding/cropping to the ground truth mask to ensure that
        it has the same dimension as the predicted volume
        """
        if not multi_view:
            return self._prepare_mask_volume(volume, axis)
        else:
            volume_padded = self._pad_to_cube(volume=volume)
            return volume_padded
    
    def _single_view_inference(self, path_model, volume, axis, mean, std, bet_mask):
        """
        Inference along one plane axis
        """
        model: SAM2UNet  = self._load_model(model=SAM2UNet(), path=path_model)
        prepared_volume: Tensor = self.prepare_volume(volume=volume, axis=axis,
                                            mean=mean, std=std,
                                            bet_mask=bet_mask, is_mask=False)
        probability_map: NDArray = self.subject_inference(model=model, volume=prepared_volume, axis=axis)
        return probability_map

    def _multi_view_inference(self, volume, paths_model, axes, mean, std, bet_mask, mode_aggregation):
        """
        Inference along each plane axis. Final prediction created by aggregating the individual single view predictions.
        """
        volume_padded: NDArray = self._pad_to_cube(volume=volume)
        bet_mask_padded: NDArray = self._pad_to_cube(volume=bet_mask.astype(np.float32)).astype(bool)
        
        models: list[SAM2UNet] = [self._load_model(SAM2UNet(), path=p) for p in paths_model]
        predictions: list = []
        
        
        for ax, model in zip(axes, models):
            prepared_volume: Tensor = self.prepare_volume(volume=volume_padded, axis=ax,
                                                mean=mean, std=std,
                                                bet_mask=bet_mask_padded, is_mask=False)
            probability_map: NDArray = self.subject_inference(model=model, volume=prepared_volume, axis=ax)
            probability_map = self._pad_to_cube(probability_map)
            predictions.append(probability_map)
        
        aggregated_probability_map = self._aggregate_predictions(predictions=predictions, mode_aggregation=mode_aggregation)
        
        return aggregated_probability_map
        
    def _multi_view_ensemble_inference(self, volume, paths_model, axes, mean, std, bet_mask, mode_aggregation):
        """
        Inference using multiple multiview ensembles. Final result is obtained by aggregating result of the ensemble
        """
        predictions: list = []
        
        for paths in paths_model:
            probability_map = self._multi_view_inference(volume=volume,
                                                         paths_model=paths,
                                                         axes=axes, mean=mean,
                                                         std=std, 
                                                         bet_mask=bet_mask,
                                                        mode_aggregation=mode_aggregation)
            predictions.append(probability_map)
            
        probability_map = self._aggregate_predictions(predictions=predictions, mode_aggregation=mode_aggregation)

        return probability_map
            
    
    def _aggregate_predictions(self, predictions: Iterable[NDArray], mode_aggregation = None):
        """
        This method aggregates multiple predictions to one prediction. Currently only mean aggregation
        is implemented, but the method can be extended to aggregation methods like majority voting
        or more elaborate strategies.
        """
        if mode_aggregation is None:
            mode_aggregation = self.mode_aggregation
            
        
        if mode_aggregation == "mean":
            probability_map = np.mean(predictions, axis=0)
            
        
        
        return probability_map
        
        
    def subject_inference(self, model:SAM2UNet, volume: Tensor, axis: int, batch_size: int = 256) -> NDArray:
        """
        Takes the prepared Tensor and divides it into batches. The batches are then passed through the model and
        batches are then concatenated into one volume again. The final tensor is converted to a numpy array for
        further processing.
        """
        model.eval()
        batches = []
        with torch.no_grad():
            # Iterate over the prepared 3 channel slices in a batch wise manner
            for i in range(0, volume.shape[0], batch_size):
                batch = volume[i: i + batch_size].to(self.device)
                pred0, pred1, pred2 = model(batch)
                
                # map logits to probabilities
                pred0 = torch.sigmoid(pred0).squeeze(dim=1)
                batches.append(pred0.cpu())

        # stack batches along the batch dimension to retrieve a 3D volume
        pred_arr = torch.cat(batches, dim=0).numpy()

        # move axis back to original position
        pred_arr = np.moveaxis(pred_arr, source=0, destination=axis)
        return pred_arr

        
        
    def prepare_volume(self,
                       volume: NDArray,
                       axis: int,
                       mean=None,
                       std=None,
                       bet_mask=None,
                       is_mask: bool = False) -> Tensor:
        
        """
        Prepares an MRI volume for inference. Ensures that for 2D mode the same slice is repeated 3 times
        and for 2.5D mode that the neighboring slices of the central slices are included to from a 3 channel input.
        """

        # Mask is always processed the same
        if is_mask:
            return self._prepare_mask_volume(volume, axis)

        # Depending on the mode the volume is prepared for 2D or 2.5D inference
        if self.mode_slice == "2D":
            return self._prepare_volume_2d(volume, axis, mean, std, bet_mask)
        else:
            return self._prepare_volume_25d(volume, axis, mean, std, bet_mask)

    def _prepare_mask_volume(self, volume: NDArray, axis: int) -> Tensor:
        """
        Method that prepares the ground truth mask to match the output dimension after inference.
        This setup is not perfect since it would be best to map the prediction into the space
        of the initial MRI image, but due to time constraints and easier implementation of this approach
        we decided to implement the evaluation ins this way.
        """
        
        # Axis in question is moved to the first position
        # This way iteration is always the same no matter the
        # axis in question
        volume = np.moveaxis(volume, source=axis, destination=0)
        slices = []
        for i in range(volume.shape[0]):
            # Iterate over each slice and add a channel dimension
            slc = volume[i, :, :]
            slc = slc[np.newaxis, :, :]
            slices.append(self.transform_mask(slc))
        
        stacked = torch.stack(slices).squeeze(dim=1).cpu().numpy()
        # Stack to a volume
        return np.moveaxis(stacked, source=0, destination=axis)

    def _prepare_volume_2d(self,
                           volume: NDArray,
                           axis: int,
                           mean, std,
                           bet_mask: NDArray) -> Tensor:
        """
        Prepares the volume for inference using 2D input. Here the slice is repeated 3 times to generate the required
        input dimensionality for the model.
        """
        
        # We need both the mri volume and the bet mask for preparation
        # Axis in question is moved to the first position
        # This way iteration is always the same no matter the
        # axis in question
        volume   = np.moveaxis(volume,   source=axis, destination=0)
        bet_mask = np.moveaxis(bet_mask, source=axis, destination=0)

        slices = []
        for i in range(volume.shape[0]):
            slc  = volume[i, :, :]
            slc = slc[np.newaxis, :, :]
            mask = bet_mask[i, :, :]
            mask = mask[np.newaxis, :, :]

            data_dict = {"slice": slc, "bet_mask": mask, "mean": mean, "std": std}
            
            # Apply 2D transform
            data_transformed = self.transform_img_2d(data_dict)
            slices.append(data_transformed["slice"])
    
        return torch.stack(slices).to(self.device)

    def _prepare_volume_25d(self,
                            volume: NDArray,
                            axis: int,
                            mean, std,
                            bet_mask: NDArray) -> Tensor:
        
        """
        Prepares the volume for inference using 2.5D input. Here both neighboring slices are added to the central slice.
        For terminal slices, the slice is repeated to match the 3 channel input requirement.
        """
        
        volume   = np.moveaxis(volume,   source=axis, destination=0)
        bet_mask = np.moveaxis(bet_mask, source=axis, destination=0)

        n_slices  = volume.shape[0]
    

        slices = []
        for i in range(n_slices):
            # You extract 3 slices so you take three indices
            indices   = np.arange(i - 1, i + 2)
            # Clip to index 0 and n_slices - 1 to handel edge slices
            # In case of an edge slice, you repeat the edge slice twice
            indices   = np.clip(indices, 0, n_slices - 1) 

            slc_stack  = volume[indices, :, :]    
            mask_stack = bet_mask[indices, :, :]  
        
        
            data_dict = {
                "slice":    slc_stack,
                "bet_mask": mask_stack.astype(bool),
                "mean":     mean,
                "std":      std,
            }
            # Pass the array through the transform
            data_transformed = self.transform_img_25d(data_dict)
        
            slices.append(data_transformed["slice"])

        return torch.stack(slices).to(self.device)
    
    
    def mask_postprocessing(self, pred_mask: NDArray) -> NDArray:
        """
        Applies all postprocessing operations to the final predicted mask.
        
        Applied operations are: 
        - Morphological closing operation using a ball with 5 voxel radius
          as a structuring element
        - Filling of holes within connected components
        - Removal of all components that are smaller than 150 voxels in size
        """
        mask = pred_mask.astype(bool)
        
        # Morphological closing operation to close gaps between yet unconnected but neighboring components
        mask = binary_closing(mask, ball(5))
        # Fill holes present in the connected components
        mask = binary_fill_holes(mask)
        # Remove all components smaller than 150 voxels
        # This threshold is empirically set
        mask = remove_small_objects(mask, min_size=150, connectivity=3)
        return mask

        

class PatientWiseEvaluator:
    """
    This class is the central evaluation class. It uses the Inference class to generate predictions for a list of subjects
    and computes all evaluation metrics that we deemed interesting.
    
    The class currently has separate methods for the training dataset with exact lesion annotations and
    for the test dataset that has resection masks instead of accurate lesion annotation. In hindsight
    it would have been possible to consolidate functions into one. 
    """

    def __init__(self,
                inference_engine: Inference = None,
                eval_id: str = "test",
                dataset: Literal["training", "test"] = "training",
                slc_wise_metadata: Path | str = c.PATH_METADATA_SLICES,
                subject_wise_metadata: Path | str = c.PATH_METADATA_SUBJECTS,
    
                mode_inference = None,
                mode_slice = None,
                path_model_single_view = None,
                paths_model_multi_view = None,
                paths_model_multi_view_ensemble = None,
                axes = None,
                mode_aggregation = None,
                multi_view = None,
                threshold: float = 0.5,
                out_dir = c.PATH_EVAL_OUT_DIR,
                group_col_name = "group",
                axis=None,
                overlap_threshold = 0.22 # Threshold for the detection criterion
                ) -> None:
        

        self.mode_inference = mode_inference
        self.mode_slice = mode_slice
        self.mode_aggregation = mode_aggregation
        self.path_model_single_view = path_model_single_view
        self.paths_model_multi_view = paths_model_multi_view
        self.paths_model_multi_view_ensemble = paths_model_multi_view_ensemble
        self.overlap_threshold = overlap_threshold
        self.axis = axis
        self.axes = axes
        
        if inference_engine is None:
            inference_engine = Inference(mode_slice=mode_slice,
                                         mode_inference=mode_inference,
                                         mode_aggregation=mode_aggregation,
                                         threshold=threshold)
        
        self.inference_engine: Inference = inference_engine
        self.multi_view = multi_view
        
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir = out_dir
        self._setup_logging()

        self.logger.info(f"Initializing PatientWiseEvaluator  [mode={mode_slice}]")



        self.threshold = threshold

        self.logger.info(f"Loading metadata from {slc_wise_metadata}")
        df_slc = pd.read_csv(slc_wise_metadata)
        df_subject = pd.read_csv(subject_wise_metadata)
        
        # Identifies all subjects that are part of the evaluation run
        if dataset == "training":
            df_subject = df_subject[df_subject[group_col_name] == "val"]
        
        elif dataset == "test":
            # These subjects were falsely included during preprocessing and either
            # include subjects that have no FCD or that has a lesion type not
            # included in the training data (FCD lesions of type I or III)
            exclude_ids: set[int] = {5, 23, 26, 45, 98, 118, 127, 131,
                                     217, 231, 238, 270, 283, 340, 353,
                                     409, 425, 231, 459}
            mask = (((df_subject["subject_id"] < 4000) & (df_subject["has_mask"] == 0)) | (df_subject["subject_id"].isin(exclude_ids)))
            df_subject = df_subject[~mask]
        else:
            raise ValueError("Invalid dataset")
        
        self.logger.info(f"Found {len(df_subject)} subjects in validation group.")

        self.df_slc = df_slc
        self.df_subject = df_subject
        self.eval_id = eval_id

    
    # This function was created by claude
    def _setup_logging(self):
        log_file = self.out_dir / f"eval_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        self.logger = logging.getLogger(f"Evaluator_{id(self)}")
        self.logger.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        self.logger.addHandler(fh)
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        self.logger.addHandler(ch)
        self.logger.info(f"Logging initialized. Saving to {log_file}")

    
    
    def voxel_eval_resection(self, pred: NDArray, gt: NDArray, subject_id: int):
        """
        Computes voxel based metrics. 
        The confusion matrix and additional derived metrics are computed
        """
        pred_bool = pred.astype(bool)
        gt_bool   = gt.astype(bool)
        
        total_pred_size = pred_bool.sum()

        # Compute all cells of the confusion matrix
        TP = (pred_bool & gt_bool).sum()
        FP = total_pred_size - TP
        FN = (~pred_bool & gt_bool).sum()
        TN = (~pred_bool & ~gt_bool).sum()
        
        has_lesion = bool(gt_bool.any())
        has_prediction = bool(pred_bool.any())
        
        summary = {
            "subject_id": subject_id,
            "has_lesion": has_lesion,
            "has_fg_prediction": has_prediction,
            "TP_voxel": int(TP),
            "FP_voxel": int(FP),
            "TN_voxel": int(TN),
            "FN_voxel": int(FN),
            "precision": TP / total_pred_size if has_prediction else 0.0,
            "false_discovery_rate": FP / total_pred_size if has_prediction else 0.0,
            "has_overlap": bool(TP > 0),
        }
    
        return summary
    
    def cluster_eval_resection(self, pred: NDArray, gt: NDArray, subject_id: int, overlap_threshold = None):
        """
        Computes all cluster based metrics. Identifies all components in both ground truth and
        prediction and then computes for how many predicted clusters the hit and pinpointing
        criterion is satisfied and how many ground truth clusters are identified
        using either of the criteria.
        
        Hit criterion: Any overlap between a predicted cluster and a gt cluster
        Pinpointing criterion: center of mass of a cluster falls into the gt mask
       
        """
        if overlap_threshold is None:
            overlap_threshold = self.overlap_threshold
        
        
        # Finds all connected components and labels them
        labeled_gt,   n_gt = label(gt)
        labeled_pred, n_pred = label(pred)

        empty_out = {
            "subject_id": subject_id,
            "n_gt_clusters": n_gt,
            "n_pred_clusters": n_pred,
            "n_hit": 0,
            "n_detected": 0,
            "n_pinpointed": 0,
            "subject_hit": False,
            "subject_detected": False,
            "subject_pinpointed": False,
            "n_gt_clusters_hit": 0,
            "n_gt_clusters_detected": 0,
            "n_gt_clusters_pinpointed": 0,
            
            "n_contained": 0,                            
            "subject_contained": False,                  
            "n_gt_clusters_contained": 0,
            }

        # If one of the masks or both are empty 
        if n_gt == 0 or n_pred == 0:
            return empty_out

      
        gt_summary   = {
            "hit": {j: False for j in range(1, n_gt+1)},
            "detected": {j: False for j in range(1, n_gt + 1)},
            "pinpointed": {j: False for j in range(1, n_gt + 1)},
            "contained": {j: False for j in range(1, n_gt + 1)}
            }
        
        # gt_masks where only one cluster if there are several is set to True
        gt_masks = {j: (labeled_gt == j) for j in range(1, n_gt + 1)}

        
        n_hit = 0
        n_detected = 0
        n_pinpointed = 0
        n_contained = 0

        for i in range(1, n_pred + 1):
            # For each connected component 
            
            pred_cluster= (labeled_pred == i)
            # computes the center of mass of the predicted cluster considered
            com_pred= tuple(int(np.round(c)) for c in center_of_mass(pred_cluster))

            hit = False
            detected = False
            pinpointed = False
            contained = False
            for j in range(1, n_gt + 1):
                gt_cluster = gt_masks[j]
                
                if (pred_cluster & gt_cluster).any():
                    hit = True
                    gt_summary["hit"][j] = True
                if self.dice_coefficient(pred_cluster, gt_cluster) > overlap_threshold:
                    detected = True
                    gt_summary["detected"][j] = True
                if gt_cluster[com_pred]:
                    pinpointed = True
                    gt_summary["pinpointed"][j] = True
                if (pred_cluster & gt_cluster).sum() == pred_cluster.sum():
                    contained = True
                    gt_summary["contained"][j] = True
                
            if hit:
                n_hit += 1
            if detected:
                n_detected += 1
            if pinpointed:
                n_pinpointed += 1
            if contained:  
                n_contained += 1 
        
        summary_out: dict = {
            "subject_id": subject_id,
            "n_gt_clusters": n_gt,
            "n_pred_clusters": n_pred,
            "n_hit": n_hit,
            "n_detected": n_detected,
            "n_pinpointed": n_pinpointed,
            "subject_hit": n_hit > 0,
            "subject_detected": n_detected > 0,
            "subject_pinpointed": n_pinpointed > 0,
            "n_gt_clusters_hit": sum(gt_summary["hit"].values()),
            "n_gt_clusters_detected": sum(gt_summary["detected"].values()),
            "n_gt_clusters_pinpointed": sum(gt_summary["pinpointed"].values()),
            
            "n_contained": n_contained,                             
            "subject_contained": n_contained > 0,                  
            "n_gt_clusters_contained": sum(gt_summary["contained"].values()),
        }

        return summary_out


    def evaluate_subject_resection(self, subject_id, axis=None):
        """
        Computes the prediction for a single subject and computes both
        voxel level and cluster level metrics.
        """
        row = self.df_subject.loc[self.df_subject["subject_id"] == subject_id]

        path_flair = row["flair"].iloc[0]
        path_mask = row["mask"].iloc[0]
        path_bet = row["bet_mask"].iloc[0]
        mean = row["mean_flair"].iloc[0]
        std = row["std_flair"].iloc[0]

        flair_volume = nib.load(path_flair).get_fdata().astype(np.float32)
        bet_mask = nib.load(path_bet).get_fdata().astype(bool)
        
        gt_mask = (nib.load(path_mask).get_fdata().astype(np.float32)
                        if pd.notna(path_mask) else np.zeros_like(flair_volume))

        pred_mask = self.inference_engine.predict(mode_inference=self.mode_inference,
                                                           mode_slice=self.mode_slice,
                                                           path_model_single_view=self.path_model_single_view,
                                                           paths_model_multi_view=self.paths_model_multi_view,
                                                           paths_model_multi_view_ensemble=self.paths_model_multi_view_ensemble,
                                                           vol_flair=flair_volume,
                                                           bet_mask=bet_mask,
                                                           axis=self.axis,
                                                           axes=self.axes,
                                                           threshold=self.threshold,
                                                           mean=mean,
                                                           std=std,
                                                           mode_aggregation=self.mode_aggregation)
    
        gt_mask = self.inference_engine.process_mask(gt_mask, axis=self.axis, multi_view=self.multi_view)

        result = self.voxel_eval_resection(pred=pred_mask, gt=gt_mask, subject_id=subject_id)
        result.update(self.cluster_eval_resection(pred=pred_mask, gt=gt_mask, subject_id=subject_id))
        return result
    
    
    def evaluate_all_resection(self, save_metrics: bool = True, axis=None):
        """
        Computes predictions for all subjects that are supposed to be tested.
        Results are aggregated and saved to a csv file
        """
        if axis is None:
            axis = self.axis
        
        subjects = sorted(self.df_subject["subject_id"].to_list())
        self.logger.info(f"Starting evaluation on {len(subjects)} subjects  [mode={self.mode_slice}].")

        results = []
        for i, sub in enumerate(subjects):
            self.logger.info(f"[{i + 1}/{len(subjects)}] Subject {sub}")
            try:
                results.append(self.evaluate_subject_resection(sub, axis=axis))
            except Exception as e:
                self.logger.error(f"Failed on subject {sub}: {e}")

        out_df = pd.DataFrame(results)
        df_csv_path  = self.out_dir / f"eval_resection_per_subject_{self.eval_id}.csv"
        out_df.to_csv(df_csv_path, index=False)

        metrics = self.compute_summary_metrics_resection(out_df)
        metrics_csv_path = self.out_dir / f"eval_resection_summary_metrics_{self.eval_id}.csv"

        if save_metrics:
            pd.DataFrame([metrics]).to_csv(metrics_csv_path, index=False)
            self.logger.info(f"Summary metrics saved to {metrics_csv_path}")

        self._log_summary_stats_resection(out_df, metrics)
        return out_df, metrics, str(df_csv_path), str(metrics_csv_path)
    
    # Not all metrics computed in this functio are part of the final report
    # A bunch of metrics were implemented to avoid any reevaluation
    def compute_summary_metrics_resection(self, df: pd.DataFrame) -> dict:
        
        df_pos = df[df["has_lesion"] == True]
        df_neg = df[df["has_lesion"] == False]
        metrics = {}
        
        metrics["n_total_subjects"] = int(len(df))
        metrics["n_resection_subjects"] = int(len(df_pos))
        metrics["n_control_subjects"] = int(len(df_neg))
        
        ###############################################################
        ###############################################################
        # Voxel level metrics
        
        metrics["voxel_empty_percent"] = float(len(df_pos[df_pos["has_fg_prediction"] == False]) / len(df_pos)) if len(df_pos) > 0 else 0.0

        total_TP = df_pos["TP_voxel"].sum()
        total_FP = df["FP_voxel"].sum() 
        total_FN = df_pos["FN_voxel"].sum()
        total_TN = df["TN_voxel"].sum()
        total_pred_voxels = total_TP + total_FP
        
        metrics["voxel_total_TP"] = int(total_TP)
        metrics["voxel_total_FP"] = int(total_FP)
        metrics["voxel_total_FN"] = int(total_FN)
        metrics["voxel_total_TN"] = int(total_TN)

        # Percentage of overlap with resection mask and healthy tissue
        metrics["voxel_precision_micro"] = float(total_TP / total_pred_voxels) if total_pred_voxels > 0 else 0.0
        metrics["voxel_fdr_micro"] = float(total_FP / total_pred_voxels) if total_pred_voxels > 0 else 0.0
        
        metrics["voxel_precision_macro_mean"] = float(df_pos["precision"].mean()) if len(df_pos) > 0 else 0.0
        metrics["voxel_fdr_macro_mean"] = float(df["false_discovery_rate"].mean()) if len(df) > 0 else 0.0
    
        ###############################################################
        ###############################################################
        # Cluster level metrics
        
        if len(df_pos) > 0:
            total_gt_clusters = df_pos["n_gt_clusters"].sum()
            total_pred_clusters = df_pos["n_pred_clusters"].sum()
            
            metrics["cluster_gt_avg_per_subject_mean"] = float(df_pos["n_gt_clusters"].mean())
        
            metrics["cluster_avg_per_subject_mean"] = float(df_pos["n_pred_clusters"].mean())
            
            total_hit = df_pos["n_hit"].sum()
            total_gt_hit = df_pos["n_gt_clusters_hit"].sum()
            total_detected = df_pos["n_detected"].sum()
            total_gt_detected = df_pos["n_gt_clusters_detected"].sum()
            total_pinpointed = df_pos["n_pinpointed"].sum()
            total_gt_pinpointed = df_pos["n_gt_clusters_pinpointed"].sum()
            total_contained = df_pos["n_contained"].sum()
            total_gt_contained = df_pos["n_gt_clusters_contained"].sum()
            
            cluster_precision = total_detected / total_pred_clusters if total_pred_clusters > 0 else 0.0
            cluster_sensitivity = total_gt_detected / total_gt_clusters if total_gt_clusters > 0 else 0.0
            
            metrics["cluster_precision_detected"] = float(cluster_precision)
            metrics["cluster_sensitivity_detected"] = float(cluster_sensitivity)
            
            metrics["cluster_f1_detected"] = float(2 * cluster_precision * cluster_sensitivity / (cluster_precision + cluster_sensitivity)
                                     if (cluster_precision + cluster_sensitivity) > 0 else 0.0)
            
            cluster_precision = total_pinpointed / total_pred_clusters if total_pred_clusters > 0 else 0.0
            cluster_sensitivity = total_gt_pinpointed / total_gt_clusters if total_gt_clusters > 0 else 0.0
            
            metrics["cluster_precision_pinpointed"] = float(cluster_precision)
            metrics["cluster_sensitivity_pinpointed"] = float(cluster_sensitivity)
            
            metrics["cluster_f1_pinpointed"] = float(2 * cluster_precision * cluster_sensitivity / (cluster_precision + cluster_sensitivity)
                                     if (cluster_precision + cluster_sensitivity) > 0 else 0.0)
            
            
            cluster_precision = total_hit / total_pred_clusters if total_pred_clusters > 0 else 0.0
            cluster_sensitivity = total_gt_hit / total_gt_clusters if total_gt_clusters > 0 else 0.0
            
            metrics["cluster_precision_hit"] = float(cluster_precision)
            metrics["cluster_sensitivity_hit"] = float(cluster_sensitivity)
            
            metrics["cluster_f1_hit"] = float(2 * cluster_precision * cluster_sensitivity / (cluster_precision + cluster_sensitivity)
                                     if (cluster_precision + cluster_sensitivity) > 0 else 0.0)
            
            
            cluster_precision = total_contained / total_pred_clusters if total_pred_clusters > 0 else 0.0
            cluster_sensitivity = total_gt_contained / total_gt_clusters if total_gt_clusters > 0 else 0.0

            metrics["cluster_precision_contained"] = float(cluster_precision)
            metrics["cluster_sensitivity_contained"] = float(cluster_sensitivity)
            metrics["cluster_f1_contained"] = float(
                2 * cluster_precision * cluster_sensitivity / (cluster_precision + cluster_sensitivity)
                if (cluster_precision + cluster_sensitivity) > 0 else 0.0)
            
            metrics["cluster_fully_contained_rate"] = float(total_contained / total_pred_clusters) if total_pred_clusters > 0 else 0.0
            
            metrics["missed_cluster_rate_hit"] = float((total_gt_clusters - total_gt_hit) / total_gt_clusters) if total_gt_clusters > 0 else 0.0
            metrics["missed_cluster_rate_detected"] = float((total_gt_clusters - total_gt_detected) / total_gt_clusters) if total_gt_clusters > 0 else 0.0
            metrics["missed_cluster_rate_pinpointed"] = float((total_gt_clusters - total_gt_pinpointed) / total_gt_clusters) if total_gt_clusters > 0 else 0.0
            
            metrics["missed_cluster_rate_contained"] = float((total_gt_clusters - total_gt_contained) / total_gt_clusters) if total_gt_clusters > 0 else 0.0

        ###############################################################
        ###############################################################
        # Subject level analysis
        
        metrics["subject_contained_rate"] = float((df_pos["subject_contained"].sum() / len(df_pos))) if len(df_pos) > 0 else 0.0
        metrics["subject_hit_rate"] = float(df_pos["subject_hit"].sum() / len(df_pos)) if len(df_pos) > 0 else 0.0
        metrics["subject_detection_rate"] = float(df_pos["subject_detected"].sum() / len(df_pos)) if len(df_pos) > 0 else 0.0
        metrics["subject_pinpointing_rate"] = float(df_pos["subject_pinpointed"].sum() / len(df_pos)) if len(df_pos) > 0 else 0.0
            
        if len(df_neg) > 0:
            tn_subjects = (df_neg["has_fg_prediction"] == False).sum()
            metrics["subject_specificity"] = float(tn_subjects / len(df_neg))
            metrics["avg_fp_clusters_per_control"] = float(df_neg["n_pred_clusters"].mean())
        else:
            metrics["subject_specificity"] = None
            metrics["avg_fp_clusters_per_control"] = None

        return metrics


    def voxel_eval(self, pred: NDArray, gt: NDArray, subject_id: int) -> dict:
        """
        Computes voxel based metrics. 
        The confusion matrix and additional derived metrics are computed
        """
        pred_bool = pred.astype(bool)
        gt_bool   = gt.astype(bool)

        # Compute all cells of the confusion matrix
        TP = (pred_bool & gt_bool).sum()
        FP = pred_bool.sum() - TP
        FN = (~pred_bool & gt_bool).sum()
        TN = (~pred_bool & ~gt_bool).sum()

        denominator_dsc = pred_bool.sum() + gt_bool.sum()
        dice = 1.0 if denominator_dsc == 0 else float(2.0 * TP / denominator_dsc)

        return {
            "subject_id": subject_id,
            "has_lesion": bool(gt_bool.any()),
            "has_fg_prediction": bool(pred_bool.any()),
            "TP_voxel": int(TP),
            "FP_voxel": int(FP),
            "TN_voxel": int(TN),
            "FN_voxel": int(FN),
            "DSC_voxel": dice,
            "recall_voxel": float(TP / (TP + FN))  if (TP + FN) > 0 else 0.0,
            "precision_voxel": float(TP / (TP + FP))  if (TP + FP) > 0 else 0.0,
            "specificity_voxel": float(TN / (TN + FP))  if (TN + FP) > 0 else 0.0,
            "has_overlap": bool(TP > 0),
        }

    def dice_coefficient(self, mask1: NDArray, mask2: NDArray) -> float:
        """Computes the dice coefficient from to binary numpy arrays

        Parameters
        ----------
        mask1 : NDArray
            Binary numpy array
        mask2 : NDArray
            Binary numpy array

        Returns
        -------
        float
            Dice coefficient
        """
        
        mask1 = mask1.astype(bool)
        mask2 = mask2.astype(bool)
        
        # If there is no roi and no prediction return 1.0
        # If there is no roi or no prediction return 0.0(no overlap / disjoint)
        if mask1.sum() == 0 and mask2.sum() == 0:
            return 1.0
        if mask1.sum() == 0 or mask2.sum() == 0:
            return 0.0
        return float(2.0 * (mask1 * mask2).sum() / (mask1.sum() + mask2.sum()))

    def compute_bounding_box(self, mask: NDArray) -> None|tuple :
        """Computes a tight bounding box around the region of interest(roi)
        in a binary mask

        Parameters
        ----------
        mask : NDArray
            3d numpy array

        Returns
        -------
        None|tuple
            None if there is no roi presents, 6-tuple defining the bounding box otherwise
        """
        coords = np.where(mask > 0)
        if len(coords[0]) == 0:
            return None
        
        bbox: tuple = (coords[0].min(), coords[0].max(),
                       coords[1].min(), coords[1].max(),
                       coords[2].min(), coords[2].max())
        return bbox
    
    def fill_bbox(self, bbox: tuple, arr: NDArray = None, shape:tuple=None) -> NDArray:
        """Takes a bounding box (6-tuple) and fills the box with True

        Parameters
        ----------
        bbox : tuple
            6-tuple containing coordinates that define the bounding box
        arr : NDArray, optional
            numpy array that has the original mask dimensions, by default None
        shape : tuple, optional
            tuple defining the shape of the original mask, by default None

        Returns
        -------
        NDArray
            Binary numpy array where the region of the bounding box is set to True

        Raises
        ------
        ValueError
            If neither array nor shape is provided in function arguments
        """
        if arr is None and shape is None:
            raise ValueError("Provide either arr or shape.")
        if shape is None:
            shape = arr.shape
        x_min, x_max, y_min, y_max, z_min, z_max = bbox
        out = np.zeros(shape, dtype=bool)
        out[x_min:x_max + 1, y_min:y_max + 1, z_min:z_max + 1] = True
        return out

    def cluster_eval(self, pred: NDArray, gt: NDArray, subject_id: int) -> dict:
        """
        Computes all cluster based metrics. Identifies all components in both ground truth and
        prediction and then computes for how many predicted clusters the hit, pinpointing
        and detection criterion is satisfied and how many ground truth clusters are identified
        using either of the criteria.
        
        Hit criterion: Any overlap between a predicted cluster and a gt cluster
        Pinpointing criterion: center of mass of a cluster falls into the gt mask
        Detection criterion: tight bounding boxes around gt and pred cluster must
                             have a DSC > 0.22
        """
        
        # Finds all connected components and labels them
        labeled_gt,   n_gt   = label(gt)
        labeled_pred, n_pred = label(pred)

        empty_out = {
            "subject_id": subject_id,
            "n_gt_clusters": n_gt,
            "n_pred_clusters": n_pred,
            "n_detected": 0,
            "n_pinpointed": 0,
            "subject_detected": False,
            "subject_pinpointed": False,
            "n_gt_clusters_detected": 0,
            "n_gt_clusters_pinpointed": 0
            }

        # If both masks are empty 
        if n_gt == 0 or n_pred == 0:
            return empty_out

        # Tracks which connected components of the ground truth mask
        # is detected or pinpointed by the prediction
        gt_summary   = {
            "detected":    {j: False for j in range(1, n_gt + 1)},
            "pinpointed":  {j: False for j in range(1, n_gt + 1)}
            }
        
        # For each label (each connected component) of the ground truth mask one binary mask is
        # created that only contains the bounding box of the corresponding label
        gt_bbox_masks = {
            j: self.fill_bbox(self.compute_bounding_box(labeled_gt == j), arr=(labeled_gt == j)) for j in range(1, n_gt + 1)
            }

        n_detected = 0
        n_pinpointed = 0

        for i in range(1, n_pred + 1):
            # For each connected component 
            
            pred_cluster= (labeled_pred == i)
            com_pred= tuple(int(np.round(c)) for c in center_of_mass(pred_cluster))
            pred_bbox= self.fill_bbox(self.compute_bounding_box(pred_cluster), arr=pred_cluster)

            detected = False
            pinpointed = False
            for j in range(1, n_gt + 1):
                gt_bbox = gt_bbox_masks[j]
                if self.dice_coefficient(pred_bbox, gt_bbox) > 0.22:
                    detected = True
                    gt_summary["detected"][j] = True
                if gt_bbox[com_pred]:
                    pinpointed = True
                    gt_summary["pinpointed"][j] = True

            if detected:
                n_detected += 1
            if pinpointed:
                n_pinpointed += 1
        
        
        summary_out: dict = {
            "subject_id": subject_id,
            "n_gt_clusters": n_gt,
            "n_pred_clusters": n_pred,
            "n_detected": n_detected,
            "n_pinpointed": n_pinpointed,
            "subject_detected": n_detected > 0,
            "subject_pinpointed": n_pinpointed > 0,
            "n_gt_clusters_detected": sum(gt_summary["detected"].values()),
            "n_gt_clusters_pinpointed": sum(gt_summary["pinpointed"].values()),
        }

        return summary_out



    def evaluate_subject(self, subject_id: int, axis = None) -> dict:
        """
        Computes the prediction for a single subject and computes both
        voxel level and cluster level metrics.
        """
        row = self.df_subject.loc[self.df_subject["subject_id"] == subject_id]

        path_flair = row["flair"].iloc[0]
        path_mask = row["mask"].iloc[0]
        path_bet = row["bet_mask"].iloc[0]
        mean = row["mean_flair"].iloc[0]
        std = row["std_flair"].iloc[0]

        flair_volume = nib.load(path_flair).get_fdata().astype(np.float32)
        bet_mask = nib.load(path_bet).get_fdata().astype(bool)
        
        gt_mask = (nib.load(path_mask).get_fdata().astype(np.float32)
                        if pd.notna(path_mask) else np.zeros_like(flair_volume))

        pred_mask = self.inference_engine.predict(mode_inference=self.mode_inference,
                                                           mode_slice=self.mode_slice,
                                                           path_model_single_view=self.path_model_single_view,
                                                           paths_model_multi_view=self.paths_model_multi_view,
                                                           paths_model_multi_view_ensemble=self.paths_model_multi_view_ensemble,
                                                           vol_flair=flair_volume,
                                                           bet_mask=bet_mask,
                                                           axis=self.axis,
                                                           axes=self.axes,
                                                           threshold=self.threshold,
                                                           mean=mean,
                                                           std=std,
                                                           mode_aggregation=self.mode_aggregation)
    
        gt_mask = self.inference_engine.process_mask(gt_mask, axis=self.axis, multi_view=self.multi_view)

        result = self.voxel_eval(pred=pred_mask, gt=gt_mask, subject_id=subject_id)
        result.update(self.cluster_eval(pred=pred_mask, gt=gt_mask, subject_id=subject_id))
        return result

    def evaluate_all(self, save_metrics: bool = True, axis=None):
        """
        Computes predictions for all subjects that are supposed to be tested.
        Results are aggregated and saved to a csv file
        """
        if axis is None:
            axis = self.axis
        subjects = sorted(self.df_subject["subject_id"].to_list())
        self.logger.info(f"Starting evaluation on {len(subjects)} subjects  [mode={self.mode_slice}].")

        results = []
        for i, sub in enumerate(subjects):
            self.logger.info(f"[{i + 1}/{len(subjects)}] Subject {sub}")
            try:
                results.append(self.evaluate_subject(sub, axis=axis))
            except Exception as e:
                self.logger.error(f"Failed on subject {sub}: {e}")

        out_df = pd.DataFrame(results)
        df_csv_path  = self.out_dir / f"eval_per_subject_{self.eval_id}.csv"
        out_df.to_csv(df_csv_path, index=False)

        metrics = self.compute_summary_metrics(out_df)
        metrics_csv_path = self.out_dir / f"eval_summary_metrics_{self.eval_id}.csv"

        if save_metrics:
            pd.DataFrame([metrics]).to_csv(metrics_csv_path, index=False)
            self.logger.info(f"Summary metrics saved to {metrics_csv_path}")

        self._log_summary_stats(out_df, metrics)
        return out_df, metrics, str(df_csv_path), str(metrics_csv_path)


    def compute_summary_metrics(self, df: pd.DataFrame) -> dict:
        df_pos = df[df["has_lesion"] == True]
        df_neg = df[df["has_lesion"] == False]
        metrics = {}

        metrics["n_total"] = len(df)
        metrics["n_lesion_subjects"] = len(df_pos)
        metrics["n_non_lesion_subjects"] = len(df_neg)

        empty_pred_count = (df_pos["has_fg_prediction"] == False).sum()
        metrics["voxel_empty_count"] = empty_pred_count
        metrics["voxel_empty_percent"] = empty_pred_count / len(df_pos) if len(df_pos) > 0 else 0

        for stat, col in [("dsc", "DSC_voxel"), ("recall", "recall_voxel"),
                          ("precision", "precision_voxel"), ("specificity", "specificity_voxel")]:
            
            metrics[f"voxel_{stat}_macro_mean"] = df_pos[col].mean()
            metrics[f"voxel_{stat}_macro_std"] = df_pos[col].std()
            metrics[f"voxel_{stat}_macro_median"] = df_pos[col].median()

        total_TP = df_pos["TP_voxel"].sum()
        total_FP = df_pos["FP_voxel"].sum()
        total_FN = df_pos["FN_voxel"].sum()
        total_TN = df_pos["TN_voxel"].sum()

        for k, v in [("voxel_total_TP", total_TP), ("voxel_total_FP", total_FP),
                     ("voxel_total_FN", total_FN), ("voxel_total_TN", total_TN)]:
            
            metrics[k] = v

        denom_dsc = 2 * total_TP + total_FP + total_FN
        metrics["voxel_dsc_micro"] = (2 * total_TP / denom_dsc) if denom_dsc > 0 else 0.0
        metrics["voxel_recall_micro"] = total_TP / (total_TP + total_FN) if (total_TP + total_FN) > 0 else 0
        metrics["voxel_precision_micro"] = total_TP / (total_TP + total_FP) if (total_TP + total_FP) > 0 else 0
        metrics["voxel_specificity_micro"] = total_TN / (total_TN + total_FP) if (total_TN + total_FP) > 0 else 0

        metrics["cluster_avg_per_subject_mean"] = df_pos["n_pred_clusters"].mean()
        metrics["cluster_avg_per_subject_std"] = df_pos["n_pred_clusters"].std()
        
        metrics["cluster_gt_avg_per_subject_mean"] = float(df_pos["n_gt_clusters"].mean())
        

        total_detected = df_pos["n_detected"].sum()
        total_pred_clusters= df_pos["n_pred_clusters"].sum()
        total_gt_clusters = df_pos["n_gt_clusters"].sum()
        total_gt_detected= df_pos["n_gt_clusters_detected"].sum()
        
        total_pinpointed = df_pos["n_pinpointed"].sum()
        total_gt_pinpointed= df_pos["n_gt_clusters_pinpointed"].sum()


        metrics["cluster_precision_detected"] = total_detected / total_pred_clusters if total_pred_clusters > 0 else 0
        metrics["cluster_sensitivity_detected"] = total_gt_detected / total_gt_clusters   if total_gt_clusters   > 0 else 0
        p, s = metrics["cluster_precision_detected"], metrics["cluster_sensitivity_detected"]
        metrics["cluster_f1_detected"] = 2 * p * s / (p + s) if (p + s) > 0 else 0
        
        metrics["cluster_precision_pinpointed"] = total_pinpointed / total_pred_clusters if total_pred_clusters > 0 else 0
        metrics["cluster_sensitivity_pinpointed"] = total_gt_pinpointed / total_gt_clusters   if total_gt_clusters   > 0 else 0
        p, s = metrics["cluster_precision_pinpointed"], metrics["cluster_sensitivity_pinpointed"]
        metrics["cluster_f1_pinpointed"] = 2 * p * s / (p + s) if (p + s) > 0 else 0
        
        metrics["missed_cluster_rate_pinpointed"] = float((total_gt_clusters - total_gt_pinpointed) / total_gt_clusters) if total_gt_clusters > 0 else 0.0
        metrics["missed_cluster_rate_detected"] = float((total_gt_clusters - total_gt_detected) / total_gt_clusters) if total_gt_clusters > 0 else 0.0
        

        n_det = df_pos["subject_detected"].sum()
        n_pin = df_pos["subject_pinpointed"].sum()
        metrics["subject_n_detected"] = n_det
        metrics["subject_detection_rate"] = n_det / len(df_pos) if len(df_pos) > 0 else 0
        metrics["subject_n_pinpointed"] = n_pin
        metrics["subject_pinpointing_rate"] = n_pin / len(df_pos) if len(df_pos) > 0 else 0

        if len(df_neg) > 0:
            tn = (df_neg["has_fg_prediction"] == False).sum()
            metrics["subject_n_true_negatives"] = tn
            metrics["subject_specificity"] = tn / len(df_neg)
        else:
            metrics["subject_n_true_negatives"] = None
            metrics["subject_specificity"] = None

        return metrics
    
    
    # This function was created by claude
    def _log_summary_stats(self, df: pd.DataFrame, metrics: dict = None):
        if metrics is None:
            metrics = self.compute_summary_metrics(df)
        sep = "=" * 80
        self.logger.info(f"\n{sep}\nEVALUATION SUMMARY  [mode={self.mode_slice}]\n{sep}")
        self.logger.info(f"Total: {metrics['n_total']}  |  FCD: {metrics['n_lesion_subjects']}  |  Controls: {metrics['n_non_lesion_subjects']}")
        self.logger.info(f"\n--- Voxel ---")
        self.logger.info(f"  Empty: {metrics['voxel_empty_percent']:.0%}  DSC micro: {metrics['voxel_dsc_micro']:.2f}  macro: {metrics['voxel_dsc_macro_mean']:.2f}")
        self.logger.info(f"\n--- Cluster ---")
        self.logger.info(f"  Precision: {metrics['cluster_precision_detected']:.2f}  Sensitivity: {metrics['cluster_sensitivity_detected']:.2f}  F1: {metrics['cluster_f1_detected']:.2f}")
        self.logger.info(f"\n--- Subject ---")
        self.logger.info(f"  Detection: {metrics['subject_detection_rate']:.0%}  Pinpointing: {metrics['subject_pinpointing_rate']:.0%}")
        if metrics["subject_specificity"] is not None:
            self.logger.info(f"  Specificity: {metrics['subject_specificity']:.0%}")

    # This function was created by claude
    def _log_summary_stats_resection(self, df: pd.DataFrame, metrics: dict = None):
        if metrics is None:
            metrics = self.compute_summary_metrics_resection(df)
        
        sep = "=" * 80
        self.logger.info(f"\n{sep}\nRESECTION EVALUATION SUMMARY  [mode={self.mode_slice}]\n{sep}")
        self.logger.info(
            f"Total: {metrics['n_total_subjects']}  |  "
            f"Resection: {metrics['n_resection_subjects']}  |  "
            f"Controls: {metrics['n_control_subjects']}"
        )

        self.logger.info(f"\n--- Voxel ---")
        self.logger.info(
            f"  Empty: {metrics['voxel_empty_percent']:.0%}  |  "
            f"Micro-Precision: {metrics['voxel_precision_micro']:.3f}  |  "
            f"Macro-Precision: {metrics['voxel_precision_macro_mean']:.3f}  |  "
            f"Micro-FDR: {metrics['voxel_fdr_micro']:.3f}  |  "
            f"Macro-FDR: {metrics['voxel_fdr_macro_mean']:.3f}"
        )

        self.logger.info(f"\n--- Cluster (Pinpointing) ---")
        self.logger.info(
            f"  Avg clusters/subject: {metrics.get('cluster_avg_per_subject_mean', float('nan')):.2f}  |  "
            f"Precision: {metrics.get('cluster_precision_pinpointed', float('nan')):.3f}  |  "
            f"Sensitivity: {metrics.get('cluster_sensitivity_pinpointed', float('nan')):.3f}  |  "
            f"F1: {metrics.get('cluster_f1_pinpointed', float('nan')):.3f}"
        )
        self.logger.info(
            f"  Missed cluster rate: {metrics.get('missed_cluster_rate_pinpointed', float('nan')):.0%}"
        )

        self.logger.info(f"\n--- Subject ---")
        self.logger.info(
            f"  Hit rate: {metrics['subject_hit_rate']:.0%}  |  "
            f"Detection rate: {metrics['subject_detection_rate']:.0%}  |  "
            f"Pinpointing rate: {metrics['subject_pinpointing_rate']:.0%}"
        )
        if metrics.get("subject_specificity") is not None:
            self.logger.info(
                f"  Specificity: {metrics['subject_specificity']:.0%}  |  "
                f"Avg FP clusters/control: {metrics.get('avg_fp_clusters_per_control', float('nan')):.2f}"
            )
        self.logger.info(sep)
        
        
        

class StatisticalAggregator:
    """
    This class takes is used to aggregate evaluations from models trained on different
    training folds and computes statistics like: mean, standard deviation and 95% 
    confidence intervals.
    """
    def __init__(self, model_name:str, aggregate_id, paths: Iterable[str|Path] = None) -> None:
        self.aggregate_id = aggregate_id
        self.paths = paths
        self.model_name = model_name
        self.df_runs = self.set_up_summary_df(self.paths) if paths is not None else None
        
        self._df_agg = None
        
        
    @property
    def df_agg(self) -> pd.DataFrame:
        
        if self._df_agg is None:
            df = self.aggregate_runs(self.df_runs)
            self._df_agg = df
        
        return self._df_agg
    
    def load_csv(self, path, sep = ",") -> pd.DataFrame:
        
        df = pd.read_csv(path, sep=sep)
        self._df_agg = df
        
        return df
        
        
    def set_up_summary_df(self, paths: str|Path) -> pd.DataFrame:
        
        paths = [Path(p) for p in paths]
        dfs = [pd.read_csv(p, sep=",") for p in paths]
        return pd.concat(dfs)
        
    def aggregate_runs(self, df=None) -> None:
        
        if df is None:
            df: pd.DataFrame = self.df_runs
            
        aggregated_metrics = []
        
        for col in df.columns:
            values = df[col].values
            
            
            mean = np.mean(values)
            
            if len(values) > 1:
                ci_lower, ci_upper = stats.t.interval(
                    0.95, len(values)-1, 
                    loc=mean, 
                    scale=stats.sem(values)
                )
            else:
                ci_lower = ci_upper = mean
            
            aggregated_metrics.append({
                "metric": col,
                "mean": mean,
                "median": np.median(values),
                "std": np.std(values, ddof=1) if len(values) > 1 else 0,
                "min": np.min(values),
                "max": np.max(values),
                "ci_95_lower": ci_lower,
                "ci_95_upper": ci_upper,
                "n_runs": len(values),
                "values": values.tolist()
            })
            
            
        df_agg = pd.DataFrame(aggregated_metrics)
        return df_agg
    
    def get_metric(self, metric_name):
        
        df = self.df_agg
        
        row = df.loc[df["metric"] == metric_name]
        metric_dict = row.iloc[0].to_dict()
        return metric_dict
    
    def format_metric(self, metric_name, use_ci=True, use_std=False, format_type="continuous"):
        """
        This method takes a metric name as input and formats it for final
        presentation. 
        """
        metric = self.get_metric(metric_name=metric_name)
        if metric is None:
            return "NA"
        
        mean = metric["mean"]
        std = metric["std"]
        ci_lower = metric["ci_95_lower"]
        ci_upper = metric["ci_95_upper"]
        
        if use_ci:
            if format_type == "percentage":
                return f"{mean*100:.1f}% [{ci_lower*100:.1f}-{ci_upper*100:.1f}%]"
            elif format_type == "continuous":
                return f"{mean:.2f} [{ci_lower:.2f}-{ci_upper:.2f}]"
            else:
                raise ValueError("Invalid format type")
            
        if use_std:
            if format_type == "percentage":
                return f"{mean*100:.1f}% ± {std*100:.1f}"
            elif format_type == "continuous":
                return f"{mean:.2f} ± {std:.1f}"
            else:
                raise ValueError("Invalid format type")
            
        
    def save_df(self, out_path=None, out_dir=None, id_to_add=None):
        id_to_add = id_to_add if id_to_add is not None else self.aggregate_id
        
        if out_path:
            parent = out_path.parent
            name = str(out_path.stem) + f"_{id_to_add}.csv"
            out_path = parent / name
        
        
        if out_dir:
            out_path = out_dir / f"aggregated_results_{id_to_add}.csv"
        
        self.df_agg.to_csv(out_path)
        


class ComparisonVisualizer:
    """
    This class is used to to create the final table to compare different models
    """
    
    def __init__(self, aggregators: Iterable[StatisticalAggregator], table_structure: dict[str,tuple[str]]):
        self.aggregators: Iterable[StatisticalAggregator] = aggregators
        
        self.table_structure: dict[str, tuple[str]] = table_structure

    def create_comparison_table(self) -> pd.DataFrame:
        """
        Creates a dataframe that contains the final table structure and formatted metrics 
        """
        data = {}
        
        for agg in self.aggregators:
            formatted_values = []
            # Iterates over the aggregated results of one model
            # Formats each metric given the specifications defined in the table structure
            # STores them in a dictionary: model_name -> list[metrics]
            for _, _, fmt, key in self.table_structure:
                val = agg.format_metric(metric_name=key, format_type=fmt)
                formatted_values.append(val)
            data[agg.model_name] = formatted_values

        df = pd.DataFrame(data)
        # Instead of a single index you have a dataframe that
        # has first the level of the intended table structure e.g. Voxel (for voxel based metrics)
        # and secondly the metric name as index
        df.index = pd.MultiIndex.from_arrays([
            [row[0] for row in self.table_structure],
            [row[1] for row in self.table_structure]
        ], names=["Level", "Metric"])

        # Table structure is basically | Level | Metric | Model1 | Model2 | Model3 ...
        return df


    # This function was mostly created by claude.ai
    def export_to_latex(self, df, out_dir = None, filename=None, header = "Some Title"):
        """
        Creates a latex table from pandas dataframe created in "create_comparison_table" method.
        """
        
        filename =  out_dir / "results_table.tex"

        n_models = len(self.aggregators)
        col_format = "ll" + "c" * n_models

        model_names = [agg.model_name for agg in self.aggregators]
        model_header = " & ".join(["Level", "Metric"] + model_names)

        # Group metrics by category, preserving order via table_structure
        rows_by_category = {}
        for cat, metric, _, _ in self.table_structure:
            rows_by_category.setdefault(cat, []).append(metric)

        lines = []
        lines.append(r"\begin{table}[ht]")
        lines.append(r"\centering")
        lines.append(rf"\caption{{{{{header}}}}}")
        lines.append(r"\label{tab:mri_comparison}")
        lines.append(r"\begin{tabular}{" + col_format + r"}")
        lines.append(r"\toprule")
        lines.append(model_header + r" \\")
        lines.append(r"\midrule")

        for cat, metrics in rows_by_category.items():
            n = len(metrics)
            for i, metric in enumerate(metrics):
                vals = df.loc[(cat, metric)].values
                val_str = " & ".join(str(v) for v in vals)

                if i == 0:
                    row = rf"\multirow{{{n}}}{{*}}{{{cat}}} & {metric} & {val_str} \\"
                else:
                    row = rf" & {metric} & {val_str} \\"
                lines.append(row)

            lines.append(r"\midrule")

        lines[-1] = r"\bottomrule"
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}")

        latex_str = "\n".join(lines)
        latex_str = latex_str.replace("%", r"\%")
        with open(filename, "w") as f:
            f.write(latex_str)

        print(f"Table exported to {filename}")



        
if __name__ == "__main__":
    
    
    # The code below was used to run the final evaluation both for the validation data and
    # the test data
    root = c.DIR_RUNS

    # Axial 2D
    ids_2d_axial = ["2D_axial_1", "2D_axial_2", "2D_axial_3", "2D_axial_4", "2D_axial_5"]
    paths_2d_axial = ["experiment_11_2D_axis_2_seed_1024_group/model_states/SAM2-UNet-20.pth",
                        "experiment_12_2D_axis_2_seed_371_group_1/model_states/SAM2-UNet-20.pth",
                        "experiment_13_2D_axis_2_seed_2566_group_2/model_states/SAM2-UNet-20.pth",
                        "experiment_14_2D_axis_2_seed_7_group_3/model_states/SAM2-UNet-20.pth",
                        "experiment_15_2D_axis_2_seed_9693_group_4/model_states/SAM2-UNet-20.pth"
                    ]
    
    
    # Axial 2.5D
    ids_axial = ["2.5D_axial_1", "2.5D_axial_2", "2.5D_axial_3", "2.5D_axial_4","2.5D_axial_5"]
    paths_axial = ["experiment_2.5D_11/model_states/SAM2-UNet-20.pth",
                        "experiment_12_2.5D_axis_2_seed_371_group_1/model_states/SAM2-UNet-20.pth",
                        "experiment_13_2.5D_axis_2_seed_2566_group_2/model_states/SAM2-UNet-20.pth",
                        "experiment_14_2.5D_axis_2_seed_7_group_3/model_states/SAM2-UNet-20.pth",
                        "experiment_15_2.5D_axis_2_seed_9693_group_4/model_states/SAM2-UNet-20.pth",
                        ]
    
    # Coronal 2.5D
    ids_coronal = ["2.5D_coronal_1", "2.5D_coronal_2", "2.5D_coronal_3", "2.5D_coronal_4", "2.5D_coronal_5"]
    paths_coronal = ["experiment_12_2.5D_axis_1_seed_1024/model_states/SAM2-UNet-20.pth",
                        "experiment_12_2.5D_axis_1_seed_371_group_1/model_states/SAM2-UNet-20.pth",
                        "experiment_13_2.5D_axis_1_seed_2566_group_2/model_states/SAM2-UNet-20.pth",
                        "experiment_14_2.5D_axis_1_seed_7_group_3/model_states/SAM2-UNet-20.pth",
                        "experiment_15_2.5D_axis_1_seed_9693_group_4/model_states/SAM2-UNet-20.pth",
                        ]
    
    # Sagittal 2.5D
    ids_sagittal = ["2.5D_sagittal_1", "2.5D_sagittal_2", "2.5D_sagittal_3", "2.5D_sagittal_4", "2.5D_sagittal_5"]
    paths_sagittal = ["experiment_13_2.5D_axis_0_seed_1024/model_states/SAM2-UNet-20.pth",
             "experiment_12_2.5D_axis_0_seed_371_group_1/model_states/SAM2-UNet-20.pth",           
             "experiment_13_2.5D_axis_0_seed_2566_group_2/model_states/SAM2-UNet-20.pth",           
             "experiment_14_2.5D_axis_0_seed_7_group_3/model_states/SAM2-UNet-20.pth",           
             "experiment_15_2.5D_axis_0_seed_9693_group_4/model_states/SAM2-UNet-20.pth",           
            ]
    
    ids_multiview = ["2.5D_multiview_1", "2.5D_multiview_2", "2.5D_multiview_3", "2.5D_multiview_4", "2.5D_multiview_5"]
    paths_multiview = zip(paths_axial, paths_coronal, paths_sagittal)
    
    groups = ["group", "group_1", "group_2", "group_3", "group_4"]
    
    paths_per_model_metrics = []
    
    out_dir = c.PATH_EVAL_OUT_DIR / "final_eval/eval_validation_run_to_get_gt_cluster_num"
    
    for index, (run_id, relative_path, group) in enumerate(zip(ids_axial, paths_axial, groups)):
        
        
        #path_checkpoint = [root / p for p in relative_path]
        path_checkpoint = root / relative_path
        evaluator = PatientWiseEvaluator(
                                         eval_id=run_id,
                                         out_dir=out_dir,
                                         group_col_name=group,
                                         slc_wise_metadata = c.PATH_METADATA_SLICES,
                                         subject_wise_metadata = c.PATH_METADATA_SUBJECTS,
                                         path_model_single_view=path_checkpoint,
                                         dataset="training",
                                         #paths_model_multi_view=path_checkpoint,
                                         #axes=(2,1,0),
                                         axis=2,
                                         threshold=0.5,
                                         mode_slice="2.5D",
                                         #mode_inference="multi_view_inference",
                                         
                                         mode_inference="single_view_inference",
                                         #multi_view=True,
                                         mode_aggregation="mean")
        _,_,_, path_metric = evaluator.evaluate_all_resection()
        paths_per_model_metrics.append(path_metric)
    
    
    stat_aggregator_2 = StatisticalAggregator("SAM2-UNET-2.5D_gt_cluster_num", "gt_cluster_num", paths_per_model_metrics)
    df_2 = stat_aggregator_2.df_agg
    stat_aggregator_2.save_df(out_dir=out_dir)
    print(df_2.head())
    