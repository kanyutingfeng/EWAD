# Reproducing EWAD

[Return to EWAD](../README.md)

Run these commands from the repository root. The six public dataset links supply frames and features. Model exports and training assets are separate files. No weights are required to verify the ZIPs.

## Reference checkpoint results

| Dataset | Seed | Epoch | Selected head | ROC-AUC (%) | AP (%) | Paper AUC (%) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| UCF-Crime | **2233** | 4 | Semantic | **77.83** | 18.14 | 76.55 |
| CCTV-Fights | 234 | 3 | Binary | 65.95 | 57.23 | 64.17 |
| UBnormal | 234 | 8 | Binary | 60.03 | 74.61 | 58.30 |

These are re-evaluations on corrected features. The published paper values are shown separately. The historical procedure uses periodic test-set evaluations for checkpoint selection and restores the best model after each epoch. UCF also selects the higher-scoring head and the best run among seeds 42, 234 and 2233. Account for this selection when interpreting results. The semantic anomaly score is one minus the softmax probability of the normal class. The evaluation repeats each window score over 16 source frames and reports frame-level ROC-AUC and average precision.

## Quick start

Use Linux, Python 3.9 and a CUDA GPU. The tested environment used PyTorch 2.4.1 and torchvision 0.19.1 with CUDA 12.1. Run all commands from this repository root.

~~~
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
~~~

Model construction looks for `~/.cache/clip/ViT-B-16.pt` and may download it on first use. For offline evaluation, populate the cache beforehand. The expected SHA-256 is `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`.

1. Download the [UCF-Crime inference weights](https://github.com/kanyutingfeng/EWAD/releases/download/ucf-seed2233/best_model.pth) (seed 2233, epoch 4) and save the file at `checkpoints/ucf/best_model.pth`. The CCTV-Fights and UBnormal scores are provided for reference. Their weights are not included in this release.
2. For UCF, place both `UCFCRIME_B16_Test_*_of_02.zip` files from `EWAD/FEATURES/UCFCRIME` in `downloads/`. Keep the official ZIP filenames. Remove older copies from that download folder before verification.
3. Run the following commands. Each feature ZIP is independent. Extract them into a **common** feature directory and preserve the internal paths.

~~~
sha256sum --check --ignore-missing checksums/models.sha256
python verify_archives.py downloads --dataset ucf --split test
mkdir -p features
for file in downloads/UCFCRIME_B16_Test_*_of_02.zip; do unzip -nq "$file" -d features; done
python code/run.py test ucf --features features
~~~

The last JSON line should give head 2, AUC approximately 0.778331 and AP approximately 0.181388. The program reports fractions. The table gives percentages. The matching binary ROC-AUC is 77.55%.

For CCTV-Fights and UBnormal, verify the respective test ZIP using `--dataset cctv` or `--dataset ub`, then extract it into the same feature root.

~~~
python code/run.py test cctv --features features
python code/run.py test ub --features features
~~~

Pass `--weights PATH` for a trusted exported model such as a model produced by training. The default model files are checked against [their recorded hashes](../checksums/models.sha256). The loader checks every required event array against its chronological SHA-256 before training or evaluation. If validation fails, start with a clean feature directory and the correct ZIPs. Pre-correction archives share filenames and sizes with the final release.

## Feature provenance and splits

| Directory under EWAD/FEATURES | Train ZIPs | Test ZIPs | Extra ZIPs | Videos |
| --- | ---: | ---: | ---: | ---: |
| UCFCRIME | 22 | 2 | 0 | 1,608 train and 290 test |
| CCTVFIGHTS | 6 | 1 | 0 | 843 train and 157 test |
| UBNORMAL | 1 | 1 | 1 | 268 train, 211 test and 64 unlisted |

Run `python verify_archives.py downloads` to check all 34 ZIPs recursively. The extra UBnormal archive is optional for training and evaluation. This release preserves the original directory names.

~~~
features/
  UCFeventbind/Train/
  UCFeventbind/Test/
  CCTVFightseventbind/
  UBNormaleventbind/
~~~

Each video has ten 512-dimensional feature sequences stored as NumPy arrays with shape (T, 512). Test lists use view index 5. The archived features match recomputation with stock OpenAI CLIP ViT-B/16 on denoised event frames. The word “eventbind” in the directory names is historical. Full EventBind event-encoder and 256-pixel spatial experiments are outside this release. UCF includes 47 repaired videos and excludes Normal_Videos307 and Normal_Videos308. Frame indices must follow numeric time order. The feature arrays already include this correction.

The CCTV-Fights split follows the actual training and evaluation lists. The paper dataset table gives a different split of 750/250. CCTV training additionally uses 1,582 UCF videos. Eight of those require historical-length, time-corrected arrays provided in `training_assets/cctv_aux_override`. These overrides apply only to CCTV training.

## Training

Extract `EWAD_training_assets.zip` into the repository root when training UCF or CCTV. This provides event counts, the UCF teacher and the CCTV overrides. Obtain the RGB teacher input features separately for UCF training. Set `RGB_ROOT` to the UCFClipFeatures directory with one subdirectory per class, matching [the training list](../code/lists/ucf/train.csv). The RGB arrays are external to the release. CCTV training also needs the UCF training feature ZIPs. UBnormal training only needs its own train and test features. Use a fresh output directory per run.

~~~
export RGB_ROOT=/path/to/UCFClipFeatures
python code/run.py check ucf --features features --rgb "$RGB_ROOT"
python code/run.py train ucf --features features --rgb "$RGB_ROOT" --output runs/ucf_2233
python code/run.py check cctv --features features
python code/run.py train cctv --features features --output runs/cctv_234
python code/run.py check ub --features features
python code/run.py train ub --features features --output runs/ub_234
~~~

The `check` command validates paths and event feature hashes without launching training. UCF training uses RGB distillation. CCTV-Fights and UBnormal use event-only training. The default seeds and evaluation heads are defined in [metrics.json](../code/metrics.json). Training writes `best_model.pth` for inference and `best_checkpoint.pth` for the original training state. The historical field `ap` in the checkpoint stores the selected AUC. Keep training states separate from model exports and only load trusted files.

This repository covers feature-based temporal detection. Raw event generation, feature extraction and spatial localization are separate workflows.
