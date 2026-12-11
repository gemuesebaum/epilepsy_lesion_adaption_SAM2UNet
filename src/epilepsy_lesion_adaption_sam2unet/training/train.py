"""
Authors:    Xinyu Xiong, Zihuang Wu, Shuangyi Tan, Wenxue Li, Feilong Tang, Ying Chen, Siying Li, Jie Ma, Guanbin Li
            SAM2-UNet: Segment Anything 2 Makes Strong Encoder for Natural and Medical Image Segmentation
            
            
Modifications done by: Paul Korte
 
"""


import os
from pathlib import Path
import argparse
import random
import numpy as np
import torch
import torch.optim as opt
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from epilepsy_lesion_adaption_sam2unet.model.SAM2UNet import SAM2UNet

#--------------------------------------------------------#
from epilepsy_lesion_adaption_sam2unet.training.dataset import MRIDatasetTrainRAM, MRIDatasetEvalRAM, MRIDatasetTrainRAM25D, MRIDatasetEvalRAM25D
from torch.utils.data import WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from torch import Tensor

from epilepsy_lesion_adaption_sam2unet.general import constants as c


from monai.metrics import DiceMetric, HausdorffDistanceMetric, ConfusionMatrixMetric,  Metric

from monai.utils.enums import MetricReduction
import logging
from datetime import datetime
import time
import sys
import torch.nn as nn
#--------------------------------------------------------#


parser = argparse.ArgumentParser("SAM2-UNet")
parser.add_argument("--hiera_path", type=str, required=True, 
                   help="path to the sam2 pretrained hiera")

parser.add_argument("--epoch", type=int, default=20, 
                    help="training epochs")
parser.add_argument("--path_state_resume", type=str, default=None)
parser.add_argument("--lr", type=float, default=0.001, help="learning rate")
parser.add_argument("--batch_size", default=12, type=int)
parser.add_argument("--weight_decay", default=5e-4, type=float)
parser.add_argument("--out_dir", type=str, default=c.DIR_RUNS)
parser.add_argument("--slc_wise_metadata", type=str, required=True)
parser.add_argument("--subject_wise_metadata", type=str, required=True)
parser.add_argument("--seed", type=int, default=1024)
parser.add_argument("--axis", type=int, default=2)
parser.add_argument("--group", type=str, default="group")
parser.add_argument("--run_id", type=str, default=None)
parser.add_argument("--mode", type=str, choices=["2d", "2.5d"], default="2d",
                    help="2d: single slice repeated to 3 channels, 2.5d: slice stacked with its two neighbours")
args = parser.parse_args()


class DiceLoss(nn.Module):
    
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        # Sigmoid function converts the raw logits to
        # probabilities
        pred = torch.sigmoid(pred)
        
        # Prediction and target are flattened to a vector for each sample of the batch
        # Dimension: (B, W*H)
        pred = pred.view(pred.shape[0], -1)
        target = target.view(target.shape[0], -1)
        
        numerator =(2.0 * (pred * target).sum(dim=1) + self.smooth)
        denominator = pred.sum(dim=1) + target.sum(dim=1) + self.smooth
        dice = numerator/denominator
        return 1.0 - dice.mean()
    
    

# The Tversky loss allows you to weigh FP or FN predictions differently
# We used this loss to try out whether higher weighting of FN (missed foreground pixels)
# gives a better training signal
class TverskyLoss(nn.Module):

    def __init__(self, smooth=1.0, alpha=0.3, beta=0.7):
        super().__init__()
        self.smooth = smooth
        self.alpha = alpha
        self.beta = beta
    
    def forward(self, pred, target):
   
        pred = torch.sigmoid(pred)
        
        pred = pred.view(pred.shape[0], -1)
        target = target.view(target.shape[0], -1)
   
        intersection = (pred * target).sum(dim=1) 
        a = pred.sum(dim=1) 
        b = target.sum(dim=1)

        numerator = (intersection + self.smooth)
        denominator = (self.alpha * (a - intersection) + 
                            self.beta * (b - intersection) + 
                            intersection + self.smooth)
        tversky = numerator / denominator
        
        return 1.0 - tversky.mean()
    

# 
class TopKCrossEntropyLoss(nn.Module):

    def __init__(self, k=10.0):
        super().__init__()
        self.k = k
    
    def forward(self, pred, target):
        
        
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        
        bce_flat = bce.view(-1)
        # Loss is only propagated through the k% of pixels with the highest loss
        # across the batch
        k_pixels = int(bce_flat.numel() * self.k / 100)
        topk_loss, _ = torch.topk(bce_flat, k_pixels, sorted=False)
        
        return topk_loss.mean()

# This is the loss used for training of our models
class CombinedDiceTopKLoss(nn.Module):
    
    def __init__(self, dice_weight=1.0, ce_weight=1.0, topk_percent=10.0, smoothing=0):
        super().__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        
        self.smoothing = smoothing
        
        self.dice_loss = DiceLoss()
        self.topk_loss = TopKCrossEntropyLoss(k=topk_percent)
    
    def forward(self, pred, target):
        
        dice = self.dice_loss(pred, target)
        
        if self.smoothing > 0:
            with torch.no_grad():
                smoothed_target = target * (1.0 - self.smoothing) + 0.5 * self.smoothing
        else:
            smoothed_target = target
    
        bce = self.topk_loss(pred, smoothed_target)
        
        return self.dice_weight * dice + self.ce_weight * bce

# One of the loss functions we tried out during training
# This one is not use for final model training
def structure_loss(
    pred: Tensor,
    mask: Tensor,
    alpha: float = 0.7,
    beta: float = 0.3,
    gamma: float = 0.3,
    weight_slice_loss_fg: float = 1.0,
    weight_slice_loss_bg: float = 1.0,
    smooth: float = 1e-6,

):
    B = pred.size(0)
    slice_target = (mask.sum(dim=(1, 2, 3)) > 0).float()  # (B,)

    flat_logits = pred.view(B, -1)

    tau = 1

    N = flat_logits.size(1)
    log_N = torch.log(torch.tensor(N, dtype=torch.float, device=pred.device))
    
    # Log-Average-Exp
    slice_pred = torch.logsumexp(flat_logits / tau, dim=1) - log_N


    slice_loss = F.binary_cross_entropy_with_logits(
        slice_pred, slice_target, reduction="none"
    )

    probs = torch.sigmoid(pred)
    
    tp = (probs * mask).sum(dim=(1, 2, 3))
    fp = (probs * (1 - mask)).sum(dim=(1, 2, 3))
    fn = ((1 - probs) * mask).sum(dim=(1, 2, 3))


    tversky = (tp + smooth) / (tp + alpha * fn + beta * fp + smooth)

    tversky_loss = torch.pow(-torch.log(tversky + smooth), gamma)
    has_fg = slice_target.bool()


    loss = torch.zeros_like(slice_loss)
    loss[has_fg] = tversky_loss[has_fg] + weight_slice_loss_fg * slice_loss[has_fg] #+ bce_loss[has_fg] 
    loss[~has_fg] = weight_slice_loss_bg * slice_loss[~has_fg]
    
    return loss.mean() 





def setup_output_dir(args):
    """
    Creates all output directories for model checkpoints, logging files 
    and tensorboard outputs
    """
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    if args.run_id is not None:
        run_dir: Path = out_dir / args.run_id
    else:
        date_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = out_dir / str(date_time)
        
    
    if (not args.path_state_resume) and run_dir.exists() and any(p.is_file() for p in run_dir.rglob("*")):
        raise ValueError(f"run_id: {args.run_id} was already used.")
    
    logs_dir = run_dir / "logging"
    tensorboard_dir = run_dir / "tensorboard"
    model_states_dir = run_dir / "model_states"
    
    for p in [run_dir, logs_dir, tensorboard_dir, model_states_dir]:
        p.mkdir(exist_ok=True)
    
    return logs_dir, tensorboard_dir, model_states_dir




# This function was created by ChatGPT
def setup_logger(logs_dir: Path, args=args):
    logs_dir = Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args.run_id is not None:
        log_filename = logs_dir / f"{args.run_id}.log"
    else:
        log_filename = logs_dir / f"{str(timestamp)}.log"

    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    # Remove existing handlers (IMPORTANT when restarting runs)
    logger.handlers.clear()

    file_handler = logging.FileHandler(log_filename, mode="w")
    stream_handler = logging.StreamHandler()

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s"
    )
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    logging.info(f"Logging initialized. Writing to {log_filename}")

# This function was created by ChatGPT
def hook(exctype, value, traceback):
    logging.error("Uncaught exception", exc_info=(exctype, value, traceback))
       
    
def save_checkpoint(path,
                    model,
                    optimizer,
                    epoch,
                    global_batch_counter,
                    scheduler=None,
                    val_loss=None,
                    dice=None,
                    soft_dice=None):
    """
    This function saves a model checkpoint and additional data to allow
    continuation of training
    """
    checkpoint = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        "epoch": epoch,
        "global_batch_counter": global_batch_counter,
        "val_loss": val_loss,
        "dice": dice,
        "soft_dice": soft_dice
    }
    torch.save(checkpoint, path)
  
    
    
def main(args):    
    
    #--------------------------------------------------------#
    logs_dir, tensorboard_dir, model_state_dir = setup_output_dir(args=args)
    
    setup_logger(logs_dir=logs_dir)
    
    logging.info(f"""
    ###############################
    Training run of SAM2_UNET model
    ###############################
    \n
    ###############################
    Parameters
    ###############################
    run_id: {args.run_id}
    batch size: {args.batch_size}
    epoch: {args.epoch}
    learning_rate: {args.lr}
    weight_decay: {args.weight_decay}
    seed: {args.seed}
    axis: {args.axis}
    mode: {args.mode}
    group: {args.group}
    \n
    """)
    
    
    logging.info("Set up datasets and dataloaders...")
    # I added per slice weights to adjust the representation of slices with and without roi to the
    # user set proportion
    
    # Initialization of training and validation datasets and dataloaders
    dataset_cls_train = MRIDatasetTrainRAM25D if args.mode == "2.5d" else MRIDatasetTrainRAM
    dataset_cls_eval = MRIDatasetEvalRAM25D if args.mode == "2.5d" else MRIDatasetEvalRAM
    dataset_train = dataset_cls_train(args.slc_wise_metadata, args.subject_wise_metadata, (args.axis), modalities=("flair",), train_on_all=False, group_col_name=args.group)
    
    logging.info(f"Length of the dataset: {len(dataset_train)}")
    current_roi_ratio = 0.5
    weights = dataset_train.get_oversampling_weights(current_roi_ratio, (1-current_roi_ratio))
    sampler = WeightedRandomSampler(weights, len(weights)//2, replacement=True)
    dataloader_train = DataLoader(dataset_train, batch_size=args.batch_size, sampler=sampler, num_workers=4)
    
    
    writer = SummaryWriter(str(tensorboard_dir))
    
    logging.info("Successful set up of train dataset and dataloader")
    dataset_eval = dataset_cls_eval(args.slc_wise_metadata, args.subject_wise_metadata, (args.axis), modalities=("flair",), group_col_name=args.group)
    dataloader_eval: DataLoader = DataLoader(dataset_eval, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    logging.info("Successful set up of all datasets and dataloaders")
    
    logging.info("Set up evaluation metrics...")
    
    #################################################################
    # Initialization of metrics that are computed using monai library
    #################################################################
    conf_matrix_roi_filtered = ConfusionMatrixMetric(
    include_background=False,
    metric_name=["sensitivity", "specificity", "precision", "f1 score"],
    reduction=MetricReduction.MEAN,
    )
    
    # Several metric aggregators are initialized that
    # track performance using different thresholds
    conf_matrix_thr_005 = ConfusionMatrixMetric(
    include_background=False,
    metric_name=["sensitivity", "specificity", "precision", "f1 score"],
    reduction=MetricReduction.MEAN,
    )
    
    conf_matrix_thr_01 = ConfusionMatrixMetric(
    include_background=False,
    metric_name=["sensitivity", "specificity", "precision", "f1 score"],
    reduction=MetricReduction.MEAN,
    )
    
    conf_matrix_thr_03 = ConfusionMatrixMetric(
    include_background=False,
    metric_name=["sensitivity", "specificity", "precision", "f1 score"],
    reduction=MetricReduction.MEAN,
    )

    conf_matrix_all_slices = ConfusionMatrixMetric(
        include_background=False,
        metric_name=["sensitivity", "specificity", "precision", "f1 score"],
        reduction=MetricReduction.MEAN,
    )
    
    soft_dice_roi_filtered = DiceMetric(include_background=False, reduction=MetricReduction.MEAN)
    
    hd_overall = HausdorffDistanceMetric(percentile=95, reduction=MetricReduction.MEAN)
    
    conf_matrix_t1w = ConfusionMatrixMetric(
        include_background=False,
        metric_name=["sensitivity", "specificity", "precision", "f1 score"],
        reduction=MetricReduction.MEAN,
    )
    hd_t1w = HausdorffDistanceMetric(percentile=95, reduction=MetricReduction.MEAN)
    
    conf_matrix_t2w_flair = ConfusionMatrixMetric(
        include_background=False,
        metric_name=["sensitivity", "specificity", "precision","f1 score"],
        reduction=MetricReduction.MEAN,
    )
    hd_t2w_flair = HausdorffDistanceMetric(percentile=95, reduction=MetricReduction.MEAN)
    
    
    conf_matrix_axial = ConfusionMatrixMetric(
        include_background=False,
        metric_name=["sensitivity", "specificity", "precision","f1 score"],
        reduction=MetricReduction.MEAN,
    )
    conf_matrix_coronal = ConfusionMatrixMetric(
        include_background=False,
        metric_name=["sensitivity", "specificity", "precision","f1 score"],
        reduction=MetricReduction.MEAN,
    )
    conf_matrix_sagittal = ConfusionMatrixMetric(
        include_background=False,
        metric_name=["sensitivity", "specificity", "precision","f1 score"],
        reduction=MetricReduction.MEAN,
    )
    
    conf_metric_flag_pairs = [
        (conf_matrix_thr_005, (c.FLAG_EVAL_PC_THR_005, c.FLAG_EVAL_RC_THR_005, c.FLAG_EVAL_SPC_THR_005, c.FLAG_EVAL_DC_THR_005)),
        (conf_matrix_thr_01, (c.FLAG_EVAL_PC_THR_01, c.FLAG_EVAL_RC_THR_01, c.FLAG_EVAL_SPC_THR_01, c.FLAG_EVAL_DC_THR_01)),
        (conf_matrix_thr_03, (c.FLAG_EVAL_PC_THR_03, c.FLAG_EVAL_RC_THR_03, c.FLAG_EVAL_SPC_THR_03, c.FLAG_EVAL_DC_THR_03)),
        
        (conf_matrix_roi_filtered, (c.FLAG_EVAL_PC_ROI_FILTERED, c.FLAG_EVAL_RC_ROI_FILTERED, c.FLAG_EVAL_SPC_ROI_FILTERED, c.FLAG_EVAL_DC_ROI_FILTERED)),
        (conf_matrix_all_slices, (c.FLAG_EVAL_PC, c.FLAG_EVAL_RC, c.FLAG_EVAL_SPC, c.FLAG_EVAL_DC)),
        (conf_matrix_axial, (c.FLAG_EVAL_PC_AXIAL, c.FLAG_EVAL_RC_AXIAL, c.FLAG_EVAL_SPC_AXIAL, c.FLAG_EVAL_DC_AXIAL)),
        (conf_matrix_coronal, (c.FLAG_EVAL_PC_CORONAL, c.FLAG_EVAL_RC_CORONAL, c.FLAG_EVAL_SPC_CORONAL, c.FLAG_EVAL_DC_CORONAL)),
        (conf_matrix_sagittal, (c.FLAG_EVAL_PC_SAGITTAL, c.FLAG_EVAL_RC_SAGITTAL, c.FLAG_EVAL_SPC_SAGITTAL, c.FLAG_EVAL_DC_SAGITTAL)),
        (conf_matrix_t1w, (c.FLAG_EVAL_PC_T1W, c.FLAG_EVAL_RC_T1W, c.FLAG_EVAL_SPC_T1W, c.FLAG_EVAL_DC_T1W)),
        (conf_matrix_t2w_flair, (c.FLAG_EVAL_PC_T2W_FLAIR, c.FLAG_EVAL_RC_T2W_FLAIR, c.FLAG_EVAL_SPC_T2W_FLAIR, c.FLAG_EVAL_DC_T2W_FLAIR))
    ]
    
    metric_accumulators: list[Metric] = [
        conf_matrix_thr_005,
        conf_matrix_thr_01,
        conf_matrix_thr_03,
        
        soft_dice_roi_filtered,
        conf_matrix_all_slices,
        conf_matrix_roi_filtered,
        hd_overall,
        conf_matrix_t1w,
        hd_t1w,
        conf_matrix_t2w_flair,
        hd_t2w_flair,
        conf_matrix_axial,
        conf_matrix_coronal,
        conf_matrix_sagittal
    ]
    
    weights = np.array([1 / (2 ** i) for i in range(3)])
    weights[-1] = 0
    weights = weights / weights.sum()
    weights_tensor = torch.from_numpy(weights).float()
    
    logging.info("Successful set up of evaluation metrics")
    
    
    logging.info("Set up model, optimizer(including scheduler)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SAM2UNet(args.hiera_path)
    model.to(device)
    optim = opt.AdamW([{"params":model.parameters(), "initial_lr": args.lr}], lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optim, args.epoch, eta_min=1.0e-7)
 
    criterion = CombinedDiceTopKLoss(topk_percent=10)
    step_size = 1000
    
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logging.info(f"Number of parameters model: {n_parameters}")
    
    best_dice = -float("inf")
    best_eval_loss = float("inf")
    batch_counter_global = 0
    


    batch_counter = 0
    for epoch in range(args.epoch):
        logging.info(f"Start epoch {epoch+1}...")
        start_time_train = time.time()
        
        train_loss = 0.0
        num_samples = 0
        batch_counter = 0
        
        prob_roi_epoch = 0.0
        prob_bg_epoch = 0.0
        
        roi_batch_count = 0
        
        model.train()
    
        for slc, mask in dataloader_train:
            
            x: Tensor  = slc
            target: Tensor  = mask
            
            if target.dim() > 4:
                x = x.flatten(0,1)
                target = target.flatten(0,1)
            
            x = x.to(device)
            target = target.to(device)
            optim.zero_grad()
            pred0, pred1, pred2 = model(x)
            loss0: Tensor = criterion(pred0, target)
            loss1: Tensor  = criterion(pred1, target)
            loss2: Tensor  = criterion(pred2, target)
            loss: Tensor = weights_tensor[0] * loss0 + weights_tensor[2] * loss1 + weights_tensor[1] * loss2
            
            train_loss += loss.item() * len(slc) 
            num_samples += len(slc)
                        
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
            optim.step()
            
            with torch.no_grad():
                train_probs = torch.sigmoid(pred0)
                # Mask out the foreground to see how confident it is on actual lesions
                fg_mask = target.bool()
                if fg_mask.any():
                    current_train_roi_prob = train_probs[fg_mask].mean().item()
                    prob_roi_epoch += current_train_roi_prob
                    roi_batch_count += 1
                else:
                    current_train_roi_prob = 0.0
                    
                current_train_bg_prob = train_probs[~fg_mask].mean().item()
                prob_bg_epoch += current_train_bg_prob
        
            
            if batch_counter_global % step_size == 0:
                logging.info("epoch:{}-{}: loss:{}".format(epoch + 1, batch_counter + 1, loss.item()))
                writer.add_scalar(c.FLAG_TRAIN_LOSS_STEP, loss.item(), batch_counter_global)
                
            batch_counter += 1
            batch_counter_global += 1
            
        logging.info(f"Shape target: {target.shape}")
        logging.info(f"Shape pred: {pred0.shape}")
        logging.info(f"Shape x: {x.shape}")
        if num_samples > 0:
            train_loss_per_epoch = train_loss / num_samples
            writer.add_scalar(c.FLAG_TRAIN_LOSS_EPOCH, train_loss_per_epoch, epoch)
            
            mean_prob_roi_epoch = prob_roi_epoch / (roi_batch_count + 1e-6)
            mean_prob_bg_epoch = prob_bg_epoch / len(dataloader_train)
            logging.info(f"Average training loss: {train_loss_per_epoch:.3}")
            logging.info(f"On training data: Mean probability roi: {mean_prob_roi_epoch:.3}, Mean probability bg: {mean_prob_bg_epoch}")
        else:
            train_loss_per_epoch = 0
        
        scheduler.step()
        
        end_time_train = time.time()
        delta_time_train = end_time_train - start_time_train
        logging.info(f"Training duration: {delta_time_train / 60} minutes")
        writer.add_scalar(c.FLAG_TIME_TRAIN, delta_time_train, epoch)
        
        
        
        eval_loss = 0
        num_samples = 0
        batch_counter_eval = 0
        
        
        roi_prob_sum = 0.0
        roi_pixel_count = 0
        background_prob_sum = 0.0
        background_pixel_count = 0
        
        
        run_hd_metric = ((epoch+1) % 5 == 0) or ((epoch + 1) == args.epoch)
        model.eval()
        for acc in metric_accumulators:
            acc.reset()
        logging.info(f"Start evaluation...")
        with torch.no_grad():
            for batch in dataloader_eval:
                
                slc, mask, subject_id, axis, img_type, num_pixels = batch
                
                
                x: Tensor = slc.to(device)
                target: Tensor = mask.to(device)
                
                subject_id: Tensor = subject_id.to(device)
                axis: Tensor = axis.to(device)
                img_type: Tensor = img_type.to(device)
                num_pixels: Tensor = num_pixels.to(device)
                
                pred0, pred1, pred2 = model(x)
                
                loss0: Tensor = criterion(pred0, target)
                loss1: Tensor  = criterion(pred1, target)
                loss2: Tensor  = criterion(pred2, target)
                loss: Tensor = weights_tensor[0] * loss0 + weights_tensor[2] * loss1 + weights_tensor[1] * loss2
                
                eval_loss += loss.item() * len(slc)
                num_samples += len(slc)
                
                
                probabilities = torch.sigmoid(pred0)
                
                pred_binary = (probabilities > 0.5).float()
                pred_binary_thr_005 = (probabilities > 0.05).float()
                pred_binary_thr_01 = (probabilities > 0.1).float()
                pred_binary_thr_03 = (probabilities > 0.3).float()
              
                #####
                roi_mask = (target == 1)
                background_mask = (target == 0)

                if roi_mask.any():
                    roi_prob_sum += probabilities[roi_mask].sum().item()
                    roi_pixel_count += roi_mask.sum().item()

                if background_mask.any():
                    background_prob_sum += probabilities[background_mask].sum().item()
                    background_pixel_count += background_mask.sum().item()
                #####   
                    
                conf_matrix_all_slices(pred_binary, target)
                
            
                mask_valid: Tensor = (num_pixels >= 0)
                
                if mask_valid.any():
                    
                    soft_dice_roi_filtered(probabilities[mask_valid], target[mask_valid])
                    conf_matrix_roi_filtered(pred_binary[mask_valid], target[mask_valid])
                    conf_matrix_thr_005(pred_binary_thr_005[mask_valid], target[mask_valid])
                    conf_matrix_thr_01(pred_binary_thr_01[mask_valid], target[mask_valid])
                    conf_matrix_thr_03(pred_binary_thr_03[mask_valid], target[mask_valid])
                    
                    if run_hd_metric:
                        mask_not_all_ones = (pred_binary == 1).all(dim=(1,2,3)).logical_not()
                        mask_not_all_zeros = (pred_binary == 0).all(dim=(1,2,3)).logical_not()
                        
                        mask_hd_overall = (mask_valid & mask_not_all_ones & mask_not_all_zeros)

                        if mask_hd_overall.any():
                            
                            hd_overall(pred_binary[mask_hd_overall], target[mask_hd_overall])
                
                    
                    mask_sagittal: Tensor = ((axis == 0) & mask_valid)
                    mask_coronal: Tensor = ((axis == 1) & mask_valid)
                    mask_axial: Tensor = ((axis == 2) & mask_valid)
                    
                    
                    
                    if mask_sagittal.any():
                        conf_matrix_sagittal(pred_binary[mask_sagittal], target[mask_sagittal])
                    if mask_coronal.any():
                        conf_matrix_coronal(pred_binary[mask_coronal], target[mask_coronal])
                    if mask_axial.any():
                        conf_matrix_axial(pred_binary[mask_axial], target[mask_axial])
                        
                        
                    mask_t1w: Tensor = ((img_type == 0) & mask_valid)
                    mask_t2w_flair: Tensor = ((img_type == 1) & mask_valid)
                    
   
                    
                    if mask_t1w.any():
                        conf_matrix_t1w(pred_binary[mask_t1w], target[mask_t1w])
                    if mask_t2w_flair.any():
                        conf_matrix_t2w_flair(pred_binary[mask_t2w_flair], target[mask_t2w_flair])
                    
                    if run_hd_metric:
                        
                        mask_hd_t1w = (mask_not_all_ones & mask_t1w & mask_not_all_ones)
                        mask_hd_t2w_flair = (mask_not_all_ones & mask_t2w_flair & mask_not_all_ones)
                        if mask_hd_t1w.any():
                            hd_t1w(pred_binary[mask_hd_t1w], target[mask_hd_t1w])
                        if mask_hd_t2w_flair.any():
                            hd_t2w_flair(pred_binary[mask_hd_t2w_flair], target[mask_hd_t2w_flair])
                
                batch_counter_eval += 1

            
            logging.info(f"Finished evaluation")
            
            eval_loss_per_epoch = eval_loss / num_samples
            
            
            logging.info(f"Start writing metrics to logger...")
            writer.add_scalar(c.FLAG_EVAL_LOSS, eval_loss_per_epoch, epoch)
            soft_dice_roi_filtered_per_epoch = soft_dice_roi_filtered.aggregate().item()
            writer.add_scalar(c.FLAG_EVAL_SOFT_DICE, soft_dice_roi_filtered_per_epoch, epoch)
            logging.info(f"Average evaluation loss: {eval_loss_per_epoch}")
            logging.info(f"Soft dice on evaluation set: {soft_dice_roi_filtered_per_epoch}")
            if run_hd_metric:
                if hd_overall.get_buffer() is not None and len(hd_overall.get_buffer()) > 0:
                    writer.add_scalar(c.FLAG_EVAL_HD95,hd_overall.aggregate().item(), epoch)
                if hd_t1w.get_buffer() is not None and len(hd_t1w.get_buffer()) > 0:
                    writer.add_scalar(c.FLAG_EVAL_HD95_T1W, hd_t1w.aggregate().item(), epoch)
                if hd_t2w_flair.get_buffer() is not None and len(hd_t2w_flair.get_buffer()) > 0:
                    writer.add_scalar(c.FLAG_EVAL_HD95_T2W_FLAIR, hd_t2w_flair.aggregate().item(), epoch)
            
            logging.info("Metrics: Recall, Specificity, Precision, Dice")
            
            
            best_dice_it = -float("inf")
            
            for i, (conf_metric, flags) in enumerate(conf_metric_flag_pairs):
                flag_precision, flag_recall, flag_specificity, flag_dice = flags
                
                ####
                # This safety check was recommend by Gemini
                if conf_metric.get_buffer() is None or len(conf_metric.get_buffer()) == 0:
                    logging.warning(f"Metric {flags} had no data this epoch. Skipping.")
                    continue
                ####
                results = conf_metric.aggregate()
                
                logging.info(f"Results: {results}")
                recall = results[0].item()
                specificity = results[1].item()
                precision = results[2].item()
                dice = results[3].item()
                
                
                if dice > best_dice_it and i > 2:
                    best_dice_it = dice

                
                writer.add_scalar(flag_precision, precision, epoch)
                writer.add_scalar(flag_recall, recall, epoch)
                writer.add_scalar(flag_specificity, specificity, epoch)
                writer.add_scalar(flag_dice, dice, epoch)
                
            ####
            mean_prob_roi = roi_prob_sum / (roi_pixel_count + 1e-8)
            mean_prob_background = background_prob_sum / (background_pixel_count + 1e-8)

            logging.info(
                    "On evaluation data: "
                    f"mean_roi_prob={mean_prob_roi:.4f}, "
                    f"mean_background_prob={mean_prob_background:.4f}, "
            )
            
            writer.add_scalar(c.FLAG_MEAN_PROB_ROI, mean_prob_roi, epoch)
            writer.add_scalar(c.FLAG_MEAN_PROB_BACKGROUND, mean_prob_background, epoch)
            ####
            
            end_time_eval = time.time()
            delta_time_eval = end_time_eval - end_time_train
            logging.info(f"Evaluation duration: {delta_time_eval / 60} minutes")
            logging.info(f"The complete loop took {(delta_time_train + delta_time_eval) / 60} minutes")
            writer.add_scalar(c.FLAG_TIME_EVAL, delta_time_eval, epoch)
            
            if best_dice_it > best_dice:
                is_best = True
            elif best_dice_it == best_dice and eval_loss_per_epoch < best_eval_loss:
                is_best = True
            else:
                is_best = False
            
            # We implemented an early stopping strategy
            # But this was not used for final model training
            # since training was relatively stable using cosine decay
            if is_best:
                best_dice = best_dice_it
                best_eval_loss = eval_loss_per_epoch
                out_path = str((model_state_dir / f'{args.run_id}_SAM2-UNet_best.pth'))
                
                logging.info(f"Saving best model at epoch: {epoch}")
                save_checkpoint(
                    path=out_path,
                    model=model,
                    optimizer=optim,
                    epoch=epoch,
                    global_batch_counter=batch_counter_global,
                    val_loss=eval_loss_per_epoch,
                    dice=best_dice
                )
                
                
            
            if (epoch+1) % 5 == 0 or (epoch+1) == args.epoch:
                out_path = str((model_state_dir / f'SAM2-UNet-{(epoch + 1)}.pth'))
                save_checkpoint(
                    path=out_path,
                    model=model,
                    optimizer=optim,
                    epoch=epoch,
                    global_batch_counter=batch_counter_global,
                    val_loss=eval_loss_per_epoch,
                    soft_dice=soft_dice_roi_filtered_per_epoch
                )
                logging.info(f"[Saving Snapshot:] {out_path}")
                
                current_lr = optim.param_groups[0]['lr']
                writer.add_scalar(c.FLAG_LEARNING_RATE_STEP, current_lr, batch_counter_global)
                
            writer.flush()
            logging.info(f"Successfully wrote metrics to logger")
      
    writer.close()
        
                

# Seeds: 1024, 371, 2566, 7, 9693 
# For final model training
def seed_torch(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


if __name__ == "__main__":
    
    sys.excepthook = hook
    seed_torch(args.seed)
    main(args)
    
    