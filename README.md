# Framecheck · Deepfake Forensics

Framecheck is a Next.js video analysis interface backed by PyTorch models. The web app is deployable on Vercel; model training and video inference run as a separate Python service because model training and GPU video analysis do not fit Vercel Function limits.

## Included models

- ResNet-50 and EfficientNet-B0 image classifiers for face crop artifacts.
- A compact 3D CNN over 16-frame clips for temporal inconsistencies.
- Grad-CAM visualization for image models and per-segment activation maps for the temporal model. Heatmaps show model activation, not definitive manipulation regions.
- Evaluation reports for accuracy, ROC AUC, precision, recall, and F1 on held-out splits.

Scores are estimates. No accuracy, including 100%, is promised: performance depends on dataset composition, compression, split quality, and the evaluation domain.

## Dataset policy and preparation

Obtain FaceForensics++, Celeb-DF v2, and/or DFDC through their official access processes and follow each dataset's terms. This repository does not bundle datasets or bypass access controls. Use the same subject-disjoint train/validation/test assignment across real and manipulated videos. Keep all versions/variants of a source video in one split to prevent leakage. Report results per dataset and compression level as well as on a cross-dataset test set.

- [FaceForensics++ project and access](https://github.com/ondyari/FaceForensics) provides multiple manipulation types and compression settings.
- [Celeb-DF paper and dataset project](https://openaccess.thecvf.com/content_CVPR_2020/html/Li_Celeb-DF_A_Large-Scale_Challenging_Dataset_for_DeepFake_Forensics_CVPR_2020_paper.html) adds higher quality face swaps.
- [Meta DFDC dataset page](https://ai.meta.com/datasets/dfdc/) provides a large in-the-wild challenge dataset.

The trainer expects one of these layouts:

```text
data/combined/
  train/{real,fake}/...
  val/{real,fake}/...
  test/{real,fake}/...
```

For ResNet-50 and EfficientNet-B0, folders contain face crops (JPG/PNG). For the 3D CNN, folders contain source videos (MP4/AVI/MOV/MKV) or subdirectories of ordered frames. To combine datasets, copy/link approved samples into the same split after assigning splits by source identity/video; keep a dataset manifest alongside the data. Decoded video clips use face-centered crops when a face is detected and center crops as fallback. Use a consistent frame rate and compression strategy.

Extract face-aligned frames for the image models from one prepared split at a time:

```bash
python -m scripts.extract_faces --input data/raw/train --output data/faces/train
python -m scripts.extract_faces --input data/raw/val --output data/faces/val
python -m scripts.extract_faces --input data/raw/test --output data/faces/test
```

Then point image-model runs to `data/faces`. Face crops are detected and aligned with OpenCV Zoo YuNet landmarks. The `models/README.md` file records the detector's source, license, and checksum.

For additional training diversity, the local FaceForensics++ DeepFakeDetection subset can be staged and cropped as training-only data:

```bash
python -m scripts.prepare_dfd_train --dataset-root data/faceforensics-full
python -m scripts.extract_faces --input data/dfd-training-videos --output data/faces-dfd/train --samples 4
```

Keep DFD out of validation and test; those remain the official FF++ splits.

### Add Celeb-DF v2 one dataset at a time

Celeb-DF v2 adds higher-quality celebrity face swaps. Access is request-based: apply through the authors' official form and follow their separate Terms to Use. The staging script below requires the authors' `List_of_testing_videos.txt`, excludes those official test videos and filename-linked source videos from training, and can stage the official test videos to a separate evaluation root. It does not overwrite FF++ validation/test folders. Run Celeb-DF by itself as the next added source; keep DFDC for a later, separate comparison.

```bash
python -m scripts.prepare_celebdf_train --dataset-root /path/to/authorized/Celeb-DF-v2 --output data/celebdf-training-videos --test-output data/celebdf-official-test-videos
python -m scripts.extract_faces --input data/celebdf-training-videos/train --output data/celebdf-yunet/train --samples 4
python -m scripts.extract_faces --input data/celebdf-training-videos/val --output data/celebdf-yunet/val --samples 4
python -m scripts.extract_faces --input data/celebdf-official-test-videos --output data/celebdf-yunet-test --samples 4
python -m scripts.train --data data/faces-yunet --extra-train-data data/celebdf-yunet/train --extra-val-data data/celebdf-yunet/val --architecture efficientnet_b0 --init-checkpoint checkpoints/yunet-efficientnet-r1/efficientnet_b0.pt --epochs 12 --batch-size 32 --patience 3 --preprocessing-id yunet-face-crop-v1+celebdf-v2 --output checkpoints/efficientnet-celebdf-r1
python -m scripts.calibrate_thresholds --data data/faces-yunet --checkpoints checkpoints/efficientnet-celebdf-r1 --architectures efficientnet_b0
python -m scripts.prepare_dfdc_holdout --dataset-root /path/to/authorized/DFDC-labeled --output data/dfdc-holdout-videos --fraction .2 --seed 2601
python -m scripts.extract_faces --input data/dfdc-holdout-videos --output data/faces-dfdc-holdout --samples 4
python -m scripts.evaluate_cohorts --checkpoints checkpoints/efficientnet-celebdf-r1 --architectures efficientnet_b0 --cohort 'FaceForensics++|All methods|c23|YuNet crops|data/faces-yunet/test' --cohort 'Celeb-DF v2|Official test|source|YuNet crops|data/celebdf-yunet-test' --cohort 'DFDC|Held-out source groups|source|YuNet crops|data/faces-dfdc-holdout'
```

The Celeb-DF development validation split is assigned by source-video key and checkpoint selection uses the macro mean validation AUC across FF++ and Celeb-DF. Threshold calibration uses FF++ validation videos only; the held-out Celeb-DF official list and DFDC groups never enter training or model selection. DFDC is accessed as a labeled public release, then a deterministic 20% source-group holdout is reserved for final evaluation. The report command writes separate video-level metrics per dataset; do not merge them into one headline score. This local DFDC partition is an experiment holdout, not Meta's hidden competition test set.

## Train

Install the requirements in an environment with PyTorch suited to your hardware. Then run one model at a time:

```bash
python -m scripts.train --data data/combined --architecture resnet50 --epochs 20 --batch-size 32 --patience 5 --grid-search
python -m scripts.train --data data/combined --architecture efficientnet_b0 --epochs 20 --batch-size 32 --patience 5 --grid-search
python -m scripts.train --data data/combined --architecture 3d_cnn --epochs 20 --batch-size 8 --patience 5 --grid-search
```

Training balances classes and source videos by default, then uses early stopping by validation AUC and a learning-rate scheduler. Image training adds flips, color variation, JPEG recompression, resizing, and occasional blur. Temporal training uses face-centered crops when decoding video clips, plus clip-consistent flip, brightness, contrast, and blur augmentation. Keep preprocessing consistent between training and inference. Checkpoints and metric JSON files are written to `checkpoints/`. Training is not run automatically during deployment. Choose thresholds using validation data and freeze them before final test evaluation; do not tune against the test set. Large datasets and 3D CNN training need substantial GPU compute.

Fine-tune the strongest saved model on the cleaned FF++ crops plus DFD training crops, then calibrate and evaluate it on the untouched FF++ splits:

```bash
python -m scripts.train --data data/faces-yunet --extra-train-data data/faces-dfd/train --architecture efficientnet_b0 --init-checkpoint checkpoints/first-run/efficientnet_b0.pt --epochs 20 --batch-size 32 --patience 5 --output checkpoints/yunet-dfd-round
python -m scripts.calibrate_thresholds --data data/faces-yunet --checkpoints checkpoints/yunet-dfd-round --architectures efficientnet_b0
```

The local Python environment has no CUDA or MPS device. The fine-tuned result below was trained in Google Colab on CUDA.

### FaceForensics++ first baseline

The local run used the official FaceForensics++ splits at c23. ResNet-50 and EfficientNet-B0 trained for three epochs on 12,688 extracted train crops; the 3D CNN trained for five epochs on 1,596 face-frame sequences. Decision cutoffs were selected on validation videos only, and the held-out test evaluation aggregated frame scores per video (840 videos). Results are saved in `checkpoints/first-run/*-metrics.json`: EfficientNet-B0 reached 0.787 accuracy / 0.735 balanced accuracy / 0.829 ROC AUC; ResNet-50 reached 0.730 / 0.621 / 0.684; the 3D CNN reached 0.649 / 0.558 / 0.582; and the ensemble reached 0.723 / 0.631 / 0.657. EfficientNet-B0 is the recommended default for this baseline. The temporal model and ensemble remain weak. These are not cross-dataset or production results.

Before a YuNet-crop EfficientNet-B0 run, audit class processing and source-video split assignment, then train only EfficientNet-B0 and calibrate its threshold from validation videos:

```bash
python -m scripts.audit_yunet_dataset --data data/faces-yunet --output reports/yunet-dataset-audit.json
python -m scripts.train --data data/faces-yunet --architecture efficientnet_b0 --epochs 12 --batch-size 32 --patience 3 --workers 2 --preprocessing-id yunet-face-crop-v1 --skip-test --output checkpoints/yunet-efficientnet-r1
python -m scripts.calibrate_thresholds --data data/faces-yunet --checkpoints checkpoints/yunet-efficientnet-r1 --architectures efficientnet_b0
```

This command starts from ImageNet weights, uses the same deterministic YuNet crops for all splits, and applies random augmentation only to training crops. Validation and test keep the same resize and normalization path. `audit_yunet_dataset` checks each crop directory's completion marker, real/fake crop coverage, and each manipulated video's source IDs against the official FF++ pair split files.

### YuNet crop comparison

The saved baseline weights were re-evaluated on the same FF++ test videos using YuNet crops, with thresholds selected on the corresponding validation crops. EfficientNet-B0 scored 0.795 accuracy / 0.774 balanced accuracy / 0.858 AUC versus 0.787 / 0.735 / 0.829 on the original crops. The weights were not retrained for this comparison, and the result is still limited to this FF++ split.

### YuNet EfficientNet-B0 fine-tuning

The subsequent EfficientNet-B0 run fine-tuned the existing checkpoint on the audited YuNet crops, using the same preprocessing for train, validation, and test. The checkpoint selected at epoch 4 had validation-selected threshold 0.6374 (maximum validation balanced accuracy). On the 840-video held-out FF++ c23 test split it scored 0.907 accuracy, 0.919 balanced accuracy, 0.969 ROC AUC, 0.986 precision, 0.901 recall, and 0.942 F1. The confusion matrix was 131 true negatives, 9 false positives, 69 false negatives, and 631 true positives. The previous YuNet-crop checkpoint scored 0.795 accuracy, 0.774 balanced accuracy, and 0.858 AUC on this split. The full video-level ROC and confusion report is in `reports/colab-effnet-verification-2026-12-14.json`.

This is an FF++ c23 in-domain result; Celeb-DF and DFDC have not been evaluated. The fine-tuned `.pt` checkpoint is kept outside Git. Updating the dashboard publishes its benchmark result, while live video inference uses the checkpoint mounted on the separate inference service.

## Run locally

```bash
npm install
npm run dev
```

Run the inference service separately; the local service loads checkpoints from `checkpoints/first-run` by default, or from the directory in `CHECKPOINT_DIR`:

```bash
python -m uvicorn deepfake_detector.service:app --host 0.0.0.0 --port 8000
```

Set `DEEPFAKE_API_URL=http://localhost:8000` in `.env.local` for the Next.js server. Put trained `.pt` files in `checkpoints/` or point `CHECKPOINT_DIR` to their folder. Supported model names at the API boundary are `Ensemble`, `ResNet-50`, `EfficientNet-B0`, and `3D CNN`.

## Deployment shape

- **Web UI:** Next.js on Vercel (or another Node host).
- **Inference:** FastAPI/PyTorch on a GPU-backed host with the trained checkpoints mounted. Set the web app's `DEEPFAKE_API_URL` to that service's HTTPS URL and restrict CORS/network access to the app origin before production use.
- **Training:** separate GPU job; do not train during a web request. Store checkpoints in private object storage or a mounted volume, not in Git.

## Privacy and upload retention

Uploads are held in browser memory only; Framecheck does not write them to browser storage. The UI offers immediate source-video deletion, automatic clearing of the upload and report after 15 minutes, and a tab-session option, plus a manual **Delete upload and report now** control. The inference service writes each request to a temporary file and removes it when analysis returns or fails. Keep the 15-minute policy selected for automatic client-side clearing.

Local-only analysis is offered only when the Next.js server and inference service are both running on the same computer. For local development, set `DEEPFAKE_API_URL=http://localhost:8000`; the UI detects the loopback target and enables local-only mode. Vercel deployments disable this option because `localhost` there points to the Vercel function container. Hosted deployments use the configured remote inference endpoint; the local-only UI option is unavailable there.

Choose **Compare all three** to run EfficientNet-B0, ResNet-50, and the 3D CNN on the same upload. The report shows each model's fake-class score, calibrated cutoff, individual verdict, and agreement or disagreement. It also shows held-out FF++ baseline references for context; those reference runs used different preprocessing, so they are not a head-to-head benchmark. The report UI includes a video evidence timeline with timestamps, frame scores, and the matching Grad-CAM overlay. Selecting a sample seeks the uploaded video and updates the activation preview. For image models and ensembles, plotted scores are fake-class probabilities for each sampled frame. The 3D CNN emits one clip-level prediction; when used alone, its timeline shows relative temporal activation influence, not per-frame probabilities. Grad-CAM highlights model activation, not a definitive manipulated region.

## Uncertainty and robustness

The report checks clip duration, sampled resolution, an estimated bitrate proxy, face-detection coverage, image blur, model disagreement, and distance to the configured decision threshold. A severe quality flag, model disagreement, or near-threshold score changes the label to **Inconclusive** while preserving the raw model label and score. The app describes these checks as heuristics: it does not contain a trained out-of-distribution detector, and bitrate alone cannot establish codec quality.

Enable **Run robustness lab** with one selected model to compare the original score against JPEG quality 40, half-size upscaling, Gaussian blur, and sparse frame sampling. A transformed score crossing the decision threshold is surfaced as a quality warning and makes the result inconclusive. This adds four inference passes; it is disabled for all-model comparison to limit latency and compute. These perturbations are diagnostic stress tests, not accuracy metrics.

## Evaluation dashboard

Open `/evaluation` to inspect saved FF++ results, confusion matrices, and cohort coverage. The snapshot includes the original-crop baseline, the earlier YuNet-crop re-evaluation, and the fine-tuned YuNet EfficientNet-B0 run. The fine-tuned run includes score-level video ROC coordinates and exact confusion counts; earlier runs without score artifacts are marked as unavailable instead of estimating curves from AUC. Re-evaluate cohorts to write true ROC points and confusion counts into the dashboard data:

```bash
python -m scripts.evaluate_cohorts --checkpoints checkpoints/yunet-crop-eval \
  --cohort 'FaceForensics++|All methods|c23|YuNet crops|data/faces-yunet/test' \
  --cohort 'Celeb-DF v2|Face swap|source|YuNet crops|data/celebdf-yunet-test' \
  --output public/evaluation/dashboard.json
```

Each cohort must use a held-out `real/` and `fake/` folder. This evaluator reuses checkpoint thresholds, including for external datasets, and never chooses thresholds from the test cohort. Add separate cohorts for each manipulation type and compression level to populate those dashboard slices. Missing cross-dataset rows remain visibly marked as not evaluated.
