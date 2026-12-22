<p align="center">
  <img src="assets/ewad.png" width="100%" alt="EWAD · Event-based video anomaly detection · ECCV 2026">
</p>

<h2 align="center">Towards Video Anomaly Detection from Event Streams:<br>A Baseline and Benchmark Datasets</h2>

<p align="center">
  Peng Wu<sup>1</sup> · Yuting Yan<sup>1</sup> · Guansong Pang<sup>2</sup> · Yujia Sun<sup>3</sup> · Qingsen Yan<sup>1</sup> · Peng Wang<sup>1</sup> · Yanning Zhang<sup>1</sup><br>
  <sub><sup>1</sup> Northwestern Polytechnical University &nbsp; · &nbsp; <sup>2</sup> Singapore Management University &nbsp; · &nbsp; <sup>3</sup> Xidian University</sub>
</p>

<p align="center">
  <a href="https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/9424.pdf"><strong>Paper PDF</strong></a> &nbsp;·&nbsp;
  <a href="https://doi.org/10.1007/978-3-032-37038-9_6"><strong>Springer</strong></a> &nbsp;·&nbsp;
  <a href="#downloads"><strong>Downloads</strong></a> &nbsp;·&nbsp;
  <a href="https://github.com/kanyutingfeng/EWAD/releases/download/ucf-seed2233/best_model.pth"><strong>Weights</strong></a> &nbsp;·&nbsp;
  <a href="#method"><strong>Method</strong></a> &nbsp;·&nbsp;
  <a href="#results"><strong>Results</strong></a> &nbsp;·&nbsp;
  <a href="#quick-start"><strong>Quick start</strong></a> &nbsp;·&nbsp;
  <a href="#citation"><strong>BibTeX</strong></a>
</p>

**When does an anomaly begin?** EWAD learns to answer this question from video-level labels. At inference, it scores each time window using only brightness changes recorded as events. This is the official ECCV 2026 release of the temporal detection code, event frames and time-ordered CLIP features.

## Datasets

[UCF-Crime](https://www.crcv.ucf.edu/projects/real-world/) covers real surveillance incidents such as burglary and road accidents. CCTV-Fights focuses on physical confrontations. [UBnormal](https://arxiv.org/abs/2111.08644) adds virtual scenes with events such as falls and smoke.

We use [v2e](https://github.com/SensorsINI/v2e) to simulate event streams from RGB videos. Each event records a local change in brightness. The examples below show how moving objects stand out as much of the static background disappears.

<p align="center">
  <img src="assets/event-pairs.png" width="100%" alt="Paired RGB images and simulated event frames showing road accidents, running, smoke, falls and fights.">
  <br><sub>Figure 1 from the paper. Each RGB image is paired with its event frame directly below.</sub>
</p>

### Downloads

**3,441 videos** · **871,919 event frames** · **34,410 feature files**. All links open Baidu Netdisk. The four-character codes are included in the URLs.

| Benchmark | Denoised PNGs | CLIP ViT-B/16 |
| :--- | :--- | :--- |
| **UCF-Crime** | [Frames ↗](https://pan.baidu.com/s/1Tw67Pk_Ys0LdErnLg8Z0xg?pwd=nrv5)  `nrv5` | [Features ↗](https://pan.baidu.com/s/1WXGuGA8_mMvHSftzztz5_A?pwd=k14y)  `k14y` |
| **CCTV-Fights** | [Frames ↗](https://pan.baidu.com/s/1Z6nrLY2jAVV7jteK7zEbHQ?pwd=iaq9)  `iaq9` | [Features ↗](https://pan.baidu.com/s/1D1LBNZGO6jUmBXCYlLelhQ?pwd=x1w5)  `x1w5` |
| **UBnormal** | [Frames ↗](https://pan.baidu.com/s/1sLS19uNu9_6FTK1G-ZlfrQ?pwd=vi45)  `vi45` | [Features ↗](https://pan.baidu.com/s/1EJRDKgFq1E8iI7H4Eke-7w?pwd=xb3b)  `xb3b` |

**For evaluation**, download the test feature ZIPs for your benchmark. **For a new encoder**, start with the denoised PNGs. Each ZIP contains complete videos and can be extracted independently into a shared directory.

<details>
<summary><strong>Release splits, file formats and time ordering</strong></summary>

| Dataset | Videos | Event frames | Train | Test | Additional videos | Feature ZIPs |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| UCF-Crime | 1,898 | 760,858 | 1,608 | 290 | 0 | 22 train + 2 test |
| CCTV-Fights | 1,000 | 95,868 | 843 | 157 | 0 | 6 train + 1 test |
| UBnormal | 543 | 15,193 | 268 | 211 | 64 unlisted | 1 train + 1 test + 1 unlisted |

- **UCF-Crime** includes 47 repaired videos and excludes `Normal_Videos307` and `Normal_Videos308`. The paper counts 1,900 videos.
- **CCTV-Fights** follows the actual training and test lists. The paper reports a 750/250 split. Training additionally uses 1,582 UCF videos.
- **UBnormal** includes 64 unlisted videos for completeness. They are excluded from training and evaluation.
- Each video has ten NumPy files, one per crop, with shape `[T, 512]`. Evaluation uses view index 5. The released features match OpenAI CLIP ViT-B/16 applied to denoised event frames. The folder names retain the historical `eventbind` suffix.
- Rows are already in chronological order. When loading PNGs, sort the final frame index numerically. Earlier feature archives have identical names and byte lengths. Use [the verification script](verify_archives.py) to detect them before extraction.

</details>

### UCF-Crime checkpoint

[**Download best_model.pth**](https://github.com/kanyutingfeng/EWAD/releases/download/ucf-seed2233/best_model.pth) · 621 MiB · [Release notes](https://github.com/kanyutingfeng/EWAD/releases/tag/ucf-seed2233)

This inference checkpoint reached **77.83% frame-level ROC-AUC** and **18.14% AP** on the corrected UCF-Crime features (seed 2233, epoch 4, semantic head). See [Results](#results) for the selection protocol. Save the file at `checkpoints/ucf/best_model.pth`.

## Method

Event activity can vary sharply across a video. EWAD uses that variation to decide which moments to sample and how strongly they should influence each other.

<p align="center">
  <img src="assets/framework.jpg" width="100%" alt="EWAD architecture with an event student, density-aware sampling, temporal attention and an RGB teacher used during training.">
</p>

1. **Sampling.** Event-density-aware sampling gives active windows more chances to enter a training sequence while retaining quieter intervals.
2. **Temporal attention.** The model uses event density and elapsed time together to weight interactions between sampled windows.
3. **RGB-to-event distillation.** During UCF-Crime training, an RGB teacher guides both the binary anomaly score and the semantic predictions. The event student runs independently at test time.

## Results

<p align="center">
  <img src="assets/temporal.png" width="100%" alt="Temporal anomaly curves for Burglary061, Shooting046 and Normal345. Pink bands mark annotated anomalies.">
  <br><sub>Figure 3 from the paper. Blue curves show model scores. Pink bands mark annotated anomaly intervals.</sub>
</p>

The table separates the published frame-level ROC-AUC from our evaluation of the checkpoints on the corrected feature release. All scores are percentages.

| Benchmark | Paper AUC | Release AUC | Release AP | Seed | Head |
| :--- | ---: | ---: | ---: | ---: | :--- |
| UCF-Crime | 76.55 | **77.83** | 18.14 | 2233 | Semantic |
| CCTV-Fights | 64.17 | **65.95** | 57.23 | 234 | Binary |
| UBnormal | 58.30 | **60.03** | 74.61 | 234 | Binary |

**Evaluation protocol.** The original training procedure selects checkpoints on the test set. UCF-Crime also selects the higher-scoring head and the best run among seeds 42, 234 and 2233. These are retrospective reproduction scores. See the [reproduction guide](docs/reproduction.md) for the full protocol and input requirements.

## Quick start

Check the two UCF-Crime test ZIPs before extracting them. The verifier uses only the Python standard library.

```bash
python verify_archives.py downloads --dataset ucf --split test
```

Extract the verified ZIPs into `features/` and save the [UCF-Crime checkpoint](#ucf-crime-checkpoint) at `checkpoints/ucf/best_model.pth`. Evaluation requires a CUDA GPU. Only the UCF-Crime weights are included in this release.

```bash
python -m pip install -r requirements.txt
python code/run.py test ucf --features features
```

[Installation, model files and training commands](docs/reproduction.md) · [Feature checksums](checksums/features_zip.sha256) · [Model checksums](checksums/models.sha256)

## Citation

If you use EWAD, the event benchmarks or the released features in your research, please cite our ECCV 2026 paper.

```bibtex
@inproceedings{wu2026ewad,
  title     = {Towards Video Anomaly Detection from Event Streams: A Baseline and Benchmark Datasets},
  author    = {Wu, Peng and Yan, Yuting and Pang, Guansong and Sun, Yujia and
               Yan, Qingsen and Wang, Peng and Zhang, Yanning},
  booktitle = {Computer Vision -- ECCV 2026},
  series    = {Lecture Notes in Computer Science},
  volume    = {17076},
  pages     = {92--109},
  publisher = {Springer Nature Switzerland},
  year      = {2026},
  doi       = {10.1007/978-3-032-37038-9_6}
}
```

[Download BibTeX](citation.bib) · [View publication](https://doi.org/10.1007/978-3-032-37038-9_6)

## Acknowledgments

We thank the authors of [VadCLIP](https://github.com/nwpu-zxr/VadCLIP), [CLIP](https://github.com/openai/CLIP), [v2e](https://github.com/SensorsINI/v2e) and the original UCF-Crime, CCTV-Fights and UBnormal datasets.

