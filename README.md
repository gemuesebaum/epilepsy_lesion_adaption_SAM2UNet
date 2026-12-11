# SAM2-UNet for Focal Cortical Dysplasia Lesion Segmentation

Lab project, Visualization and Medical Image Analysis (WiSe 2025/26), University of Bonn.

This repository adapts **SAM2-UNet** (Xiong et al.) to the automatic segmentation of **Focal Cortical Dysplasia (FCD) Type II** lesions in brain MRI. SAM2-UNet is a U-shaped segmentation network that uses the pretrained hierarchical SAM2 image encoder as its backbone. It was chosen because it performs well on camouflaged object detection, a task that is conceptually close to FCD detection: in both cases the target barely stands out from its surroundings.

The repository contains the full pipeline: data download, preprocessing, training (2D and 2.5D), inference with post-processing, and subject-wise evaluation. The full write-up is in [`report/SemLabStyle/report.pdf`](report/SemLabStyle/report.pdf).

---

## Summary of findings

**FCD lesion detection is an ill-posed problem.** FCD Type II lesions are subtle, and up to 30% of them are missed during conventional visual assessment of the MRI. Their boundaries are poorly defined, so the ground truth itself is uncertain: the training masks are consensus annotations by two neuroradiologists, and the external test set only provides *resection* masks. A resection mask is larger than the lesion and often fragmented. The labels the model learns from and the labels it is evaluated against are therefore both noisy approximations of the true lesion.

**SAM2-UNet is fundamentally a 2D model.** The encoder was pretrained on natural RGB images. MRI volumes therefore have to be fed slice by slice, and the network never sees the full three-dimensional anatomy. The most context we could give it is a 2.5D input: a slice stacked with its two neighbours in place of the RGB channels. 2.5D models consistently outperformed the 2D baseline. Together with prior work, in which 3D models achieved the best balance between sensitivity and specificity, this supports our view that **volumetric 3D context is essential for this task** and that a 2D architecture is a structural limitation.

**Further observations:**
- **Sensitivity vs. specificity:** every model showed the trade-off that is common in the FCD literature. Averaging the axial, coronal and sagittal models increased specificity but cost sensitivity.
- **Domain shift:** performance dropped clearly on the external multi-site test set (IDEAS). The most likely cause is the small, single-scanner training cohort. Data augmentation could not compensate for it.
- **No baseline:** no baseline (e.g. a 3D nnU-Net) was trained under identical conditions. We therefore cannot say how much of this behaviour is specific to SAM2-UNet.

**Takeaway:** a strong 2D foundation model is not a drop-in solution for subtle 3D lesion segmentation. Promising next steps are 3D foundation-model-based architectures, multi-site training data and test sets with precise lesion annotations.

---

## Data

No data is included in this repository. Both datasets are public on OpenNeuro:

| | Training | External test (IDEAS) |
|---|---|---|
| OpenNeuro ID | `ds004199` | `ds005602` |
| Subjects | 85 FCD Type II + 85 healthy controls | 34 FCD Type II + 83 healthy controls |
| Scanner | single site, 3T Siemens | two sites, 3T GE |
| Modalities | T1w + T2w-FLAIR | T1w + T2w-FLAIR |
| Ground truth | lesion masks (consensus of two neuroradiologists) | resection masks |

---

## Pipeline

### Preprocessing
Built with **Nipype**: each step is a node with NIfTI input and output.

1. **RAS reorientation** to the canonical orientation
2. **Brain extraction** with [HD-BET](https://github.com/MIC-DKFZ/HD-BET) (test-time augmentation enabled)
3. **FLAIR → T1w co-registration**: affine registration with ANTs (Mattes mutual information); the lesion mask is transformed with nearest-neighbour interpolation
4. **Resampling** to 1 mm isotropic voxels
5. **Cropping** to the brain bounding box (10-voxel margin)
6. **Normalisation statistics**: z-score statistics computed over brain voxels only, within the 0.5–99.5 percentile range, and applied on the fly during training

Per-subject and per-slice metadata CSVs are written afterwards and drive the dataloaders.

### Model and training
- **Input modes:**
  - `2d`: one slice repeated across the three input channels
  - `2.5d`: a slice stacked with its two neighbours; at the volume edges the boundary slice is repeated
- **Inputs:** models are trained on **T2w-FLAIR** slices only, resized to 224 × 224
- **Loss:** Dice + top-k binary cross-entropy (the 10% hardest pixels), applied to all three decoder outputs
- **Optimiser:** AdamW with cosine learning-rate decay and gradient clipping
- **Class imbalance:** lesion slices are oversampled to a 50/50 ratio with a `WeightedRandomSampler`
- **Augmentation:** inspired by nnU-Net v2 (rotation, translation, mirroring, intensity and contrast changes, bias field, Gaussian noise, patch shuffling)
- **Logging:** TensorBoard (loss, Dice, HD95, sensitivity, specificity, precision)

### Inference and post-processing
The `Inference` class (`evaluation/evaluation.py`) supports:
- **Single-view inference:** one model, one anatomical axis
- **Multi-view inference:** one model per axis, probability maps averaged
- **Multi-view ensembles:** several multi-view models aggregated

Post-processing: morphological closing (ball, radius 5), hole filling, and removal of components smaller than 150 voxels.

### Evaluation
`PatientWiseEvaluator` computes metrics at three levels:
- **Voxel level:** Dice, recall, precision
- **Cluster level:** a lesion counts as detected if the bounding-box Dice > 0.22, and as pinpointed if the predicted centre of mass lies inside the lesion
- **Subject level:** detection rate and specificity on healthy controls

`StatisticalAggregator` combines the results of five subject-wise 80/20 splits.

---

## Usage

### 1. Installation
Requires Python 3.12, a CUDA GPU (PyTorch wheels for CUDA 12.1) and [`git-annex`](https://git-annex.branchable.com/) for downloading the data with DataLad.

```bash
uv sync                      # or: pip install -r requirements.txt
source .venv/bin/activate
```

Run all commands below from the repository root: the data folder is resolved relative to the working directory (`./Data`). Set `PROJECT_ROOT` or `DATA_ROOT` to change this.

### 2. Download the data
```bash
# training set (ds004199) -> Data/unprocessed
python -c "from epilepsy_lesion_adaption_sam2unet.general.download import download_dataset_datalad; download_dataset_datalad()"
# external test set IDEAS (ds005602) -> Data/eval_ideas_unprocessed
python -m epilepsy_lesion_adaption_sam2unet.general.download
```

### 3. Preprocess
```bash
python -m epilepsy_lesion_adaption_sam2unet.preprocessing.preprocessing        # training set -> Data/processed
python -m epilepsy_lesion_adaption_sam2unet.preprocessing.preprocessing_eval   # IDEAS test set
```

### 4. Create a subject-wise train/validation split
This adds a column (here `group`) to the subject metadata CSV:
```bash
python -c "from epilepsy_lesion_adaption_sam2unet.training.subject_wise_split import subject_wise_split; \
subject_wise_split('Data/processed/summary_subject_metadata.csv', test_size=0.2, col_name='group', random_state=55)"
```

### 5. Train
Download the pretrained SAM2 Hiera-L checkpoint, [`sam2_hiera_large.pt`](https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt), then run:

```bash
python -m epilepsy_lesion_adaption_sam2unet.training.train \
  --hiera_path /path/to/sam2_hiera_large.pt \
  --slc_wise_metadata Data/processed/summary_slc_metadata.csv \
  --subject_wise_metadata Data/processed/summary_subject_metadata.csv \
  --group group \
  --mode 2.5d \
  --axis 2 \
  --epoch 20 --batch_size 12 --lr 1e-4 --weight_decay 0.01 \
  --run_id my_run
```

- `--axis`: `0` sagittal, `1` coronal, `2` axial
- **Report settings:** the hyperparameters above are the ones used in the report
- **Outputs:** checkpoints, logs and TensorBoard files are written to `runs/<run_id>/`

### 6. Evaluate
Evaluation is configured in Python through `PatientWiseEvaluator`. The `__main__` block of `evaluation/evaluation.py` contains the configuration used for the report; adapt the checkpoint paths to your own runs.

---

## Repository structure
```
src/epilepsy_lesion_adaption_sam2unet/
├── general/          constants, data download, helpers
├── preprocessing/    Nipype preprocessing pipelines (training and IDEAS test set)
├── training/         datasets (2D / 2.5D), subject-wise split, training script
├── model/            SAM2-UNet architecture
├── sam2/, sam2_configs/   SAM2 backbone code and configs (from the original SAM2 / SAM2-UNet repos)
├── evaluation/       inference, post-processing, subject-wise evaluation, LaTeX tables
└── nnunet/           data conversion for nnU-Net (prepared, not used in the report)
report/               lab report (LaTeX source + PDF)
```

## Acknowledgements
The SAM2-UNet architecture and the SAM2 backbone code come from Xiong et al. (*SAM2-UNet: Segment Anything 2 Makes Strong Encoder for Natural and Medical Image Segmentation*) and Meta's SAM2. Thanks to Prof. Thomas Schultz and Annalena Lange for proposing and supervising this project.
