"""
Author: Paul Korte
"""



from pathlib import Path
import os


########################################################################
# Openneuro dataset constants
########################################################################
URL_OPENNEURO = "https://github.com/OpenNeuroDatasets/"
DATASET_ID = "ds004199"
SNAPSHOT_TAG = "1.0.6"


########################################################################
# Path constants
########################################################################

PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", Path().cwd()))

DATA_ROOT = Path(os.getenv("DATA_ROOT", PROJECT_ROOT / "Data"))



DIR_DATA_EVAL_IDEAS_UNPROCESSED = DATA_ROOT / "eval_ideas_unprocessed"
DIR_DATA_EVAL_IDEAS_PROCESSED = DATA_ROOT / "eval_ideas_processed"

DIR_DATA_UNPROCESSED: Path = DATA_ROOT  / "unprocessed"
DIR_DATA_PROCESSED: Path = DATA_ROOT  / "processed"
DIR_RUNS = PROJECT_ROOT / "runs"

PATH_METADATA_SUBJECTS = DIR_DATA_PROCESSED / "summary_subject_metadata.csv"
PATH_METADATA_SLICES = DIR_DATA_PROCESSED / "summary_slc_metadata.csv"

PATH_METADATA_SUBJECTS_EVAL = DIR_DATA_EVAL_IDEAS_PROCESSED / "summary_subject_metadata.csv"
PATH_METADATA_SLICES_EVAL = DIR_DATA_EVAL_IDEAS_PROCESSED / "summary_slc_metadata.csv"

PATH_EVAL_OUT_DIR = DATA_ROOT / "evaluation"

PATH_TEST_STATE = DIR_RUNS / "experiment_1_2D_seed_1024_weight_decay/model_states/SAM2-UNet-20.pth"

########################################################################
# Image constants
########################################################################

#TARGET_SIZE = 256
TARGET_SIZE = 224

########################################################################
# Training
########################################################################

STEP = 50
FLAG_TRAIN_LOSS_STEP = "loss_train_step"
FLAG_TRAIN_LOSS_EPOCH = "loss_train_epoch"

MIN_PIXELS_ROI = 0


FLAG_EVAL_PC = "precision_eval"
FLAG_EVAL_RC = "recall_eval"
FLAG_EVAL_SPC = "specificity_eval"
FLAG_EVAL_DC = "dice_eval"


FLAG_MEAN_PROB_ROI = "mean_probability_roi"
FLAG_MEAN_PROB_BACKGROUND = "mean_probability_background"

#----------------------------------------------------------------------------------------------#
# All of these metrics are evaluated based on slices that contain > MIN_PIXELS_ROI pixels of roi
 
FLAG_EVAL_LOSS = "loss_eval"
FLAG_EVAL_SOFT_DICE = "soft_dice_eval"
FLAG_EVAL_HD95 = "hd95_eval"

FLAG_EVAL_PC_ROI_FILTERED = "precision_eval_roi_filtered"
FLAG_EVAL_RC_ROI_FILTERED = "recall_eval_roi_filtered"
FLAG_EVAL_SPC_ROI_FILTERED = "specificity_eval_roi_filtered"
FLAG_EVAL_DC_ROI_FILTERED = "dice_eval_roi_filtered"

FLAG_EVAL_PC_THR_005 = "precision_eval_roi_filtered_thr_0.05"
FLAG_EVAL_RC_THR_005 = "recall_eval_roi_filtered_thr_0.05"
FLAG_EVAL_SPC_THR_005 = "specificity_eval_roi_filtered_thr_0.05"
FLAG_EVAL_DC_THR_005 = "dice_eval_roi_filtered_thr_0.05"

FLAG_EVAL_PC_THR_01 = "precision_eval_roi_filtered_thr_0.1"
FLAG_EVAL_RC_THR_01 = "recall_eval_roi_filtered_thr_0.1"
FLAG_EVAL_SPC_THR_01 = "specificity_eval_roi_filtered_thr_0.1"
FLAG_EVAL_DC_THR_01 = "dice_eval_roi_filtered_thr_0.1"

FLAG_EVAL_PC_THR_03 = "precision_eval_roi_filtered_thr_0.3"
FLAG_EVAL_RC_THR_03 = "recall_eval_roi_filtered_thr_0.3"
FLAG_EVAL_SPC_THR_03 = "specificity_eval_roi_filtered_thr_0.3"
FLAG_EVAL_DC_THR_03 = "dice_eval_roi_filtered_thr_0.3"

FLAG_EVAL_PC_AXIAL = "precision_eval_axial"
FLAG_EVAL_RC_AXIAL = "recall_eval_axial"
FLAG_EVAL_SPC_AXIAL = "specificity_eval_axial"
FLAG_EVAL_DC_AXIAL = "dice_eval_axial"

FLAG_EVAL_PC_CORONAL = "precision_eval_coronal"
FLAG_EVAL_RC_CORONAL = "recall_eval_coronal"
FLAG_EVAL_SPC_CORONAL = "specificity_eval_coronal"
FLAG_EVAL_DC_CORONAL = "dice_eval_coronal"

FLAG_EVAL_PC_SAGITTAL = "precision_eval_sagittal"
FLAG_EVAL_RC_SAGITTAL = "recall_eval_sagittal"
FLAG_EVAL_SPC_SAGITTAL = "specificity_eval_sagittal"
FLAG_EVAL_DC_SAGITTAL = "dice_eval_sagittal"

FLAG_EVAL_PC_T1W = "precision_eval_t1w"
FLAG_EVAL_RC_T1W = "recall_eval_t1w"
FLAG_EVAL_SPC_T1W = "specificity_eval_t1w"
FLAG_EVAL_DC_T1W = "dice_eval_t1w"
FLAG_EVAL_HD95_T1W = "hd95_eval_t1w"

FLAG_EVAL_PC_T2W_FLAIR = "precision_eval_t2w_flair"
FLAG_EVAL_RC_T2W_FLAIR= "recall_eval_t2w_flair"
FLAG_EVAL_SPC_T2W_FLAIR = "specificity_eval_t2w_flair"
FLAG_EVAL_DC_T2W_FLAIR = "dice_eval_t2w_flair"
FLAG_EVAL_HD95_T2W_FLAIR = "hd95_eval_t2w_flair"

#----------------------------------------------------------------------------------------------#

FLAG_TIME_TRAIN = "time_per_epoch_train"
FLAG_TIME_EVAL = "time_per_epoch_eval"
FLAG_LEARNING_RATE_STEP = "learning_rate_step"


SAM2_HIERA_L_CONFIG_NAME = "sam2_hiera_l"