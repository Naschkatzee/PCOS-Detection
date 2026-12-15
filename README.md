# PCOS Detection from Ovarian Ultrasound Images

Bachelor's thesis project comparing ResNet-50, DINOv2-small and the Ultrasound Foundation Model (USFM) for three-class classification of 2D ovarian ultrasound images: Dominant Follicle, Normal and Polycystic Ovary (PCO).

The repository provides dataset auditing, duplicate-aware splitting, transfer learning, a learning-rate and fine-tuning ablation, test evaluation, visualisation and Grad-CAM. This is an exploratory image classification study, not a clinically validated PCOS diagnostic system.

## 1. Recorded final results

The December 2026 experiment series contains 54 complete 300-epoch training histories (18 per architecture). The best checkpoint is selected by validation macro F1. The following results are saved in `experiments/<model>/final_test/`. All three prediction files contain the same 42 test images and reference labels.

| Model | Accuracy | Balanced accuracy | Macro F1 | Macro ROC-AUC | Macro AP |
|---|---:|---:|---:|---:|---:|
| ResNet-50 | 0.8810 | 0.8736 | 0.8870 | 0.9544 | 0.9272 |
| DINOv2-small | **0.9286** | **0.9111** | **0.9236** | **0.9899** | **0.9708** |
| USFM | 0.7143 | 0.7097 | 0.7355 | 0.8605 | 0.7981 |

| Model | Selected run | Best epoch | Validation macro F1 |
|---|---|---:|---:|
| ResNet-50 | `resnet_r15_none_lr1e4_300ep` | 51 | 0.9069 |
| DINOv2-small | `dinov2_d18_none_lr3e6_300ep` | 21 | 0.8692 |
| USFM | `usfm_u16_none_lr3e5_300ep` | 197 | 0.8427 |

All three selected runs use full fine-tuning. The run identities above are matched to the saved final metrics by checkpoint epoch and validation macro F1. Earlier exploratory experiments are stored separately in `experiments_archive_tests/` and are not the final comparison.

## 2. Repository layout

```text
PCOS-Detection/
├── configs/train.yaml              # legacy example configuration
├── dataset/                        # obtain/generate locally (not included)
│   ├── raw/ovarian_ultrasound/
│   └── splits/
├── external/USFM/                  # upstream code and weights required locally
├── experiments/
│   ├── resnet/
│   ├── dinov2/
│   └── usfm/
│       # each model has all/, partial/, none/, final_test/
├── experiments_archive_tests/      # earlier exploratory runs
├── reports/                        # generated locally
├── src/
│   ├── data/                       # audit, splits, dataset, transforms
│   ├── models/                     # pretrained model adapters
│   ├── training/                   # training entry points and shared engine
│   ├── evaluation/                 # test evaluation
│   ├── experiments/                # experiment files and indexing
│   ├── visualisation/              # plots and galleries
│   └── xai/                        # Grad-CAM
├── select_best_models.py
└── requirements.txt
```

## 3. Installation

Download or clone this repository and open a terminal in its root directory. Commands below use Windows PowerShell, with single-line Python commands that also work in other shells. Python 3.10 or 3.11 is a reasonable starting point; the exact original environment is not locked in the repository.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install tqdm tabulate timm scipy
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The PyTorch command is an example CUDA 12.1 environment; use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) if your hardware requires another build. On Linux/macOS activate with `source .venv/bin/activate`. Training automatically selects CUDA if available, otherwise CPU. Full fine-tuning can be expensive, particularly for USFM. Use the original batch size for reproduction; reducing it to fit memory changes the experiment. Internet access is needed for the initial ImageNet and Hugging Face model downloads.

### USFM setup

The uploaded repository snapshot contains an empty `external/USFM/` directory, not the upstream implementation or pretrained checkpoint. Obtain the official USFM source and the authors' pretrained weights from the [USFM project](https://github.com/openmedlab/USFM) and place them as follows:

```text
external/USFM/
├── usdsgen/modules/backbone/vision_transformer.py
├── usdsgen/utils/modelutils.py
└── assets/FMweight/USFM_latest.pth
```

If needed, clone the upstream repository into the empty directory:

```powershell
git clone https://github.com/openmedlab/USFM.git external/USFM
```

Follow the upstream dependency and checkpoint download instructions; do not replace the pretrained checkpoint with random weights. The exact upstream commit and checkpoint checksum are not recorded in this snapshot. Verify the imports and weight loading before training:

```powershell
python -c "from src.models.usfm import create_usfm_classifier; m=create_usfm_classifier(); print(type(m).__name__)"
```

The adapter remaps shared relative position bias to individual Transformer blocks. The classification head and `fc_norm` are newly initialised; the loading report can include missing position-index buffers and unused pretraining keys. Inspect any additional missing backbone weights rather than ignoring them. Only load trusted checkpoints.

## 4. Dataset preparation

Use the [Borna et al. ovarian ultrasound dataset](https://github.com/HananSaadat/ovarian_ultrasound_dataset) ([paper](https://doi.org/10.3389/fphys.2025.1520898)). Download the original images and arrange the three class folders directly under the following root (do not introduce an additional enclosing folder):

```text
dataset/raw/ovarian_ultrasound/
├── Dominant_Follicle/   # class 0
├── Normal/             # class 1
└── PCO/                # class 2
```

The original dataset contains 301 images. The classification workflow uses a cleaned dataset; the expected historical split is 213 training, 42 validation and 42 test images. The final test files contain 20 Dominant Follicle, 6 Normal and 16 PCO images.

Run the audit and split generation from the repository root:

```powershell
python -m src.data.audit_dataset --data dataset/raw/ovarian_ultrasound --output reports/dataset_audit
python -m src.data.create_splits --inventory reports/dataset_audit/image_inventory.csv --near-duplicates reports/dataset_audit/near_duplicates.json --output dataset/splits --maximum-phash-distance 2 --seed 42
python -m src.visualisation.visualize_batch --output reports/figures/training_batch.png --no-show
```

The audit records SHA-256 and perceptual hashes and reports near-duplicate pairs up to distance 5. The split script removes exact and perceptual-hash-zero duplicates, groups retained similar images at distance <= 2, and uses grouped stratification (7 folds for the first holdout, 6 for the second). It checks that paths and similarity groups do not cross splits. This is not a guarantee of patient-level independence.

Inspect `dataset/splits/split_summary.json`, `removed_duplicates.csv`, `train.csv`, `validation.csv`, and `test.csv`. Keep the generated splits fixed for all runs. The original split CSVs and raw images are not distributed in this snapshot; regenerated splits may differ across dataset revisions, OS path conventions or scikit-learn versions. For the closest reproduction, obtain the original split CSVs from the author and compare the regenerated test paths with the saved `final_test/predictions.csv` (normalise slash direction when comparing). Matching test paths alone does not establish identical training and validation membership.

## 5. Training protocol

All final-series runs use 300 epochs, batch size 8, 224 x 224 inputs, AdamW, cross-entropy, weight decay 0.0001, seed 42 and zero data-loader workers. ResNet and DINOv2 use dropout 0.2; USFM has its own architecture settings and does not expose a dropout CLI option. The command-line arguments and saved `config.json` files are authoritative; `configs/train.yaml` is not the configuration of the final runs.

| Freeze mode | ResNet-50 | DINOv2-small | USFM |
|---|---|---|---|
| `all` | Head only | Head only | Head + `fc_norm` |
| `partial` | `layer4` + head | Last two Transformer blocks + head | Last two blocks + head + `fc_norm` |
| `none` | Full fine-tuning | Full fine-tuning | Full fine-tuning |

ResNet uses ImageNet pretrained weights, DINOv2 uses `facebook/dinov2-small`, and USFM uses the separate ultrasound-pretrained checkpoint. All use ImageNet normalisation. ResNet uses square resizing and conservative training augmentation; DINOv2 resizes to 256 and uses random training crops and centre evaluation crops, with flips and small rotations during training. USFM uses bicubic square resizing without random augmentation. Evaluation preprocessing is deterministic.

### Quick smoke test (optional)

```powershell
python -m src.training.train_resnet --epochs 1 --experiment-name smoke_resnet --experiments-root experiments_smoke --freeze-mode all
```

This checks the pipeline, not final model performance.

### Reproduce the three selected configurations

Run these commands if you want to retrain only the final selected configurations rather than all 54 runs. New timestamped directories are created automatically. The ResNet wrapper generates training plots; DINOv2 and USFM training entry points generate them directly. Do not pass `--evaluate-test` during hyperparameter search.

```powershell
python -m src.training.run_resnet_experiment --experiment-name resnet_r15_none_lr1e4_300ep --experiments-root experiments/resnet/none --freeze-mode none --epochs 300 --batch-size 8 --image-size 224 --num-workers 0 --learning-rate 1e-4 --weight-decay 1e-4 --dropout 0.2 --seed 42
python -m src.training.train_dinov2 --experiment-name dinov2_d18_none_lr3e6_300ep --experiments-root experiments/dinov2/none --freeze-mode none --epochs 300 --batch-size 8 --image-size 224 --num-workers 0 --learning-rate 3e-6 --weight-decay 1e-4 --dropout 0.2 --seed 42 --model-name facebook/dinov2-small
python -m src.training.train_usfm --experiment-name usfm_u16_none_lr3e5_300ep --experiments-root experiments/usfm/none --freeze-mode none --epochs 300 --batch-size 8 --image-size 224 --num-workers 0 --learning-rate 3e-5 --weight-decay 1e-4 --seed 42
```

### Reproduce the complete 54-run ablation (alternative)

The six learning rates are `1e-3`, `3e-4`, `1e-4`, `3e-5`, `1e-5`, `3e-6`. Each is tested with each of the three freeze modes for each model. The following PowerShell loop reproduces the saved naming convention and settings. It is an alternative to the three commands above, not an additional required step.

```powershell
$rates = @('1e-3','3e-4','1e-4','3e-5','1e-5','3e-6')
foreach ($model in @('resnet','dinov2','usfm')) {
    $i = 0
    foreach ($mode in @('all','partial','none')) {
        foreach ($lr in $rates) {
            $i++
            $tag = $lr.Replace('-','')
            $prefix = $model.Substring(0,1)
            $label = $mode
            if ($mode -eq 'all' -and $model -eq 'dinov2') { $label = 'linear' }
            if ($mode -eq 'all' -and $model -eq 'usfm') { $label = 'frozen' }
            $name = '{0}_{1}{2:00}_{3}_lr{4}_300ep' -f $model,$prefix,$i,$label,$tag
            $module = "src.training.train_$model"
            if ($model -eq 'resnet') { $module = 'src.training.run_resnet_experiment' }
            $extra = @()
            if ($model -ne 'usfm') { $extra += @('--dropout','0.2') }
            if ($model -eq 'dinov2') { $extra += @('--model-name','facebook/dinov2-small') }
            python -m $module --experiment-name $name --experiments-root "experiments/$model/$mode" --freeze-mode $mode --epochs 300 --batch-size 8 --image-size 224 --num-workers 0 --learning-rate $lr --weight-decay 1e-4 --seed 42 @extra
            if ($LASTEXITCODE -ne 0) { throw "Training failed: $name" }
        }
    }
}
```

Each run stores `config.json`, `history.json`, `status.json`, `logs.txt`, `best_checkpoint.pt` and training plots. The checkpoint is saved when validation macro F1 improves, not necessarily at epoch 300. Check `status.json` and the logs if a run fails. The snapshot also includes an unsuccessful DINOv2 full-fine-tuning smoke test; it is not part of the 54 complete histories.

## 6. Select checkpoints using validation results

```powershell
python select_best_models.py
```

This recursively scans the three model directories, requires exactly 300 history entries and a local `best_checkpoint.pt`, and ranks runs by maximum validation macro F1. **The downloaded snapshot has no `.pt` or `.pth` files**, so the script will not rank the archived histories until the corresponding checkpoints are restored or the runs are retrained. The histories themselves can be inspected without checkpoints. Do not choose the winner using test metrics.

## 7. Evaluate the selected models on the test set

Set the variables below to the actual newly generated (or restored) training directories. The historical directory names are shown for reference; they contain histories but not checkpoints in the distributed snapshot.

```powershell
$r = 'experiments/resnet/none/2026-12-06_19-38-15_resnet_r15_none_lr1e4_300ep'
$d = 'experiments/dinov2/none/2026-12-08_12-16-22_dinov2_d18_none_lr3e6_300ep'
$u = 'experiments/usfm/none/2026-12-08_15-18-06_usfm_u16_none_lr3e5_300ep'
python -m src.evaluation.evaluate_resnet --experiment-dir $r --output-dir reproduced_results/resnet
python -m src.evaluation.evaluate_dinov2 --experiment-dir $d --output-dir reproduced_results/dinov2
python -m src.evaluation.evaluate_usfm --experiment-dir $u --output-dir reproduced_results/usfm
```

Using separate output directories preserves the original `final_test` results. Each evaluator loads the selected training configuration and checkpoint and evaluates the fixed test CSV. Outputs include `metrics.json`, `predictions.csv`, `logs.txt` and a confusion matrix figure. ResNet reports additional precision/recall/F1 metrics; DINOv2 and USFM also calculate macro ROC-AUC directly.

If restoring a Windows-generated config on Linux, update local dataset/split paths and normalise backslashes in split CSV paths before loading. Do not change class labels or split membership.

## 8. Generate plots and inspect saved results

ROC, precision-recall and confidence analysis can be regenerated directly from the saved predictions, without retraining or downloading model weights. To avoid changing archived results, copy them first:

```powershell
foreach ($model in @('resnet','dinov2','usfm')) {
    $out = "reproduced_plots/$model"
    New-Item -ItemType Directory -Force $out | Out-Null
    Copy-Item "experiments/$model/final_test/predictions.csv" $out
    python -m src.visualisation.plot_roc_curves --experiment-dir $out
    python -m src.visualisation.plot_precision_recall_curves --experiment-dir $out
    python -m src.visualisation.plot_confidence_analysis --experiment-dir $out
}
```

For new predictions, substitute `reproduced_results/<model>` for the output directory. ROC and PR scripts save `roc_metrics.json` and `precision_recall_metrics.json` as well as figures. Macro AP is the mean of the three one-vs-rest average precision values. Confidence analysis saves `confidence_summary.json` and confidence plots.

Training curves require only `history.json`:

```powershell
python -m src.visualisation.plot_training_history --experiment-dir $r
```

Prediction galleries require the original images and a `config.json` containing `dataset_root`. Copy the selected run configuration into the evaluation directory before generating galleries:

```powershell
Copy-Item "$r/config.json" reproduced_results/resnet/config.json
python -m src.visualisation.plot_prediction_gallery --experiment-dir reproduced_results/resnet --examples 9 --seed 42
```

Repeat with the corresponding DINOv2 and USFM configurations if desired.

## 9. Grad-CAM explainability

Grad-CAM requires the trained checkpoint, configuration, original images and matching predictions in the **same training experiment directory**. If evaluation was saved separately, copy its `predictions.csv` into the corresponding training directory first.

```powershell
Copy-Item reproduced_results/resnet/predictions.csv "$r/predictions.csv"
Copy-Item reproduced_results/dinov2/predictions.csv "$d/predictions.csv"
Copy-Item reproduced_results/usfm/predictions.csv "$u/predictions.csv"
python -m src.xai.gradcam_resnet --experiment-dir $r --examples-per-class 1 --include-errors --target-mode predicted
python -m src.xai.gradcam_transformers --model dinov2 --experiment-dir $d --examples-per-class 1 --include-errors --target-mode predicted
python -m src.xai.gradcam_transformers --model usfm --experiment-dir $u --examples-per-class 1 --include-errors --target-mode predicted
```

Use `--target-mode true` to explain the reference class instead. The scripts save heatmaps and a manifest under the experiment's `xai/` directory. For Transformer models, compare all three class targets on the same image:

```powershell
python -m src.xai.compare_gradcam_targets --model dinov2 --experiment-dir $d --row-index 0
python -m src.xai.compare_gradcam_targets --model usfm --experiment-dir $u --row-index 0
```

These are qualitative explanations, not verified follicle localisations or clinical evidence.

## 10. Experiment index and ResNet ablation plot

The index script scans only immediate child directories, so point it at a specific freeze-mode folder rather than the top-level nested `experiments/` directory:

```powershell
python -m src.experiments.build_index --experiments-root experiments/resnet/all --output reports/comparisons/resnet_all/experiment_index.csv
python -m src.experiments.build_index --experiments-root experiments/resnet/partial --output reports/comparisons/resnet_partial/experiment_index.csv
python -m src.experiments.build_index --experiments-root experiments/resnet/none --output reports/comparisons/resnet_none/experiment_index.csv
python -c "import pandas as pd; from pathlib import Path; p=Path('reports/comparisons'); pd.concat([pd.read_csv(p / ('resnet_'+m) / 'experiment_index.csv') for m in ['all','partial','none']],ignore_index=True).to_csv(p/'resnet_index.csv',index=False)"
python -c "import pandas as pd; import matplotlib.pyplot as plt; d=pd.read_csv('reports/comparisons/resnet_index.csv'); d=d[d.epochs==300]; d.groupby('freeze_mode').validation_macro_f1.max().reindex(['all','partial','none']).plot.bar(ylabel='Best validation macro F1'); plt.tight_layout(); plt.savefig('reports/comparisons/resnet_finetuning_ablation.png',dpi=200)"
```

The index also writes readable CSV and Markdown summaries. The legacy `plot_resnet_ablation.py` specifically selects three older 15-epoch experiment names (`resnet_frozen_15ep`, `resnet_partial_15ep`, `resnet_full_15ep`), so it cannot directly plot the current 300-epoch search. The command above instead plots the maximum validation macro F1 per freeze mode from the current index. Do not evaluate every search run on the test set.

## 11. Reproducibility and limitations

- Saved final predictions and metrics are available immediately. Recreating the trained weights requires the original data, split files or equivalent regenerated splits, pretrained weights and training environment.
- Dataset, reports and model checkpoints are excluded by the repository's ignore rules; the supplied snapshot does not contain the raw images, original split CSVs or checkpoints. Exact numerical reproduction cannot be guaranteed without these artifacts and pinned dependency/model versions.
- Random seeds and deterministic PyTorch settings reduce variability but do not guarantee identical results across GPUs or software versions.
- The dataset is small and imbalanced; the test set contains only 42 images. The reported results measure agreement with image-level dataset labels, not clinical PCOS diagnosis. No external-site or prospective validation is established by these experiments.
- The repository license is MIT; dataset and pretrained model terms must be checked separately.

## References and resources

- Borna et al. (2025): https://doi.org/10.3389/fphys.2025.1520898
- Dataset: https://github.com/HananSaadat/ovarian_ultrasound_dataset
- ResNet-50: https://pytorch.org/vision/stable/models/resnet.html
- DINOv2-small: https://huggingface.co/facebook/dinov2-small
- USFM: https://github.com/openmedlab/USFM
- Grad-CAM: https://github.com/jacobgil/pytorch-grad-cam
