<p align="center">
  <img src="https://i.imgur.com/waxVImv.png" alt="MBZUAI Oryx">
</p>

<h1 align="center">S<sup>2</sup>-JEPA: Self-Sparsifying Representations in<br>Joint-Embedding Predictive Architectures</h1>

<p align="center"><b>ICLR 2027</b></p>

<div align="center">

[![Paper](https://img.shields.io/badge/Paper-PDF-007D65)](https://openreview.net/pdf?id=xf3A7EBait)
[![OpenReview](https://img.shields.io/badge/OpenReview-ICLR_2027-8C1B13)](https://openreview.net/forum?id=xf3A7EBait)
[![arXiv](https://img.shields.io/badge/arXiv-2612.29447-B31B1B?logo=arxiv)](https://arxiv.org/abs/2612.29447)
[![Project Page](https://img.shields.io/badge/Project-Page-0072B2)](https://mbzuai-oryx.github.io/S2-JEPA/)
[![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github)](https://github.com/mbzuai-oryx/S2-JEPA)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

</div>

<p align="center">
  <a href="https://shravfolio.vercel.app">Shravan Venkatraman</a><sup>1</sup>,
  <a href="https://amshaker.github.io/">Abdelrahman M Shaker</a><sup>1</sup>,
  <a href="https://scholar.google.fi/citations?user=_KlvMVoAAAAJ&hl=en">Rao Muhammad Anwer</a><sup>1,2</sup>,
  <a href="https://salman-h-khan.github.io/">Salman Khan</a><sup>1,3</sup>,
  <a href="https://sites.google.com/view/fahadkhans/home">Fahad Shahbaz Khan</a><sup>1,4</sup>
</p>

<p align="center">
  <i><sup>1</sup>Mohamed bin Zayed University of Artificial Intelligence ·
  <sup>2</sup>Aalto University ·
  <sup>3</sup>Australian National University ·
  <sup>4</sup>Linköping University</i>
</p>

---

> **TL;DR.** S<sup>2</sup>-JEPA learns highly sparse visual representations
> without labels or a separate reference run. Loss curvature controls when
> sparsity increases, while representation density controls the update scale.

<p align="center">
  <a href="assets/s2jepa_explainer.mp4">
    <img src="assets/explainer_preview.gif" width="96%" alt="Animated preview of the S2-JEPA explainer video">
  </a>
</p>
<p align="center"><i>
A two-minute animated overview of the sparsity cliff, the two feedback
controllers, and the results.
Click the preview to <a href="assets/s2jepa_explainer.mp4">watch the full video</a>.
</i></p>

<p align="center">
  <img src="assets/controller.png" width="96%" alt="S2-JEPA training controller">
</p>
<p align="center"><i>
Sparsity pacing updates the target mean. Magnitude correction updates the
learning-rate scale. The reference-free configuration uses signals from the
current training run.
</i></p>

## 📌 Overview

Rectified LpJEPA controls the expected density of its projector
representations through the target mean, yet its accuracy degrades sharply as
representations approach extreme sparsity. We show that much of this sparsity
cliff is an optimization cost rather than a limit of the sparse code: sparse
targets shrink gradients and reduce parameter movement, and early
sparsification limits the formation of informative features.

S<sup>2</sup>-JEPA addresses both costs with two feedback controllers driven by
signals measured during training:

- **Sparsity pacing** lowers the target mean in small steps. The reference-free
  configuration uses the recent trend and variability of the loss curvature
  to decide whether to advance or hold.
- **Magnitude correction** estimates the missing update strength from the
  active fraction of the representation. Eligibility checks keep the
  correction active only while the optimizer shows a movement shortfall.

Training begins with a ten-epoch warm-up. The warm-up density becomes the
internal reference for the rest of the run. The released configurations use
the reference-free controller and require no labels, probe set, or dense
reference training run.

<p align="center">
  <img src="assets/training_trace.png" width="72%" alt="S2-JEPA training trace on CIFAR-100">
</p>
<p align="center"><i>
The target becomes progressively sparser after warm-up. The update scale grows
only while the reference-free checks keep magnitude correction active.
</i></p>

## ✨ Key Results

The table reports the main reference-free results from the paper. Values are
the mean and sample standard deviation over three runs.

| Dataset | Method | Projector sparsity | Encoder accuracy | Projector accuracy |
| :-- | :-- | --: | --: | --: |
| CIFAR-100 | Rectified LpJEPA, `mu=0` | 44.33 ± 0.09 | 57.24 ± 0.78 | **48.13 ± 0.57** |
| CIFAR-100 | Rectified LpJEPA, `mu=-2.5` | 95.49 ± 0.04 | 44.56 ± 0.76 | 32.28 ± 0.30 |
| CIFAR-100 | **S<sup>2</sup>-JEPA, reference-free** | **95.91 ± 0.02** | **58.97 ± 0.31** | **46.73 ± 0.35** |
| ImageNet-100 | Rectified LpJEPA, `mu=0` | 26.14 ± 0.28 | **76.88 ± 0.26** | **69.86 ± 0.69** |
| ImageNet-100 | Rectified LpJEPA, `mu=-2.5` | 95.62 ± 0.20 | 70.98 ± 0.17 | 61.80 ± 0.10 |
| ImageNet-100 | **S<sup>2</sup>-JEPA, reference-free** | **95.26 ± 0.39** | **74.73 ± 0.86** | **66.04 ± 0.38** |

At about 96% sparsity on CIFAR-100, S<sup>2</sup>-JEPA improves frozen
encoder accuracy by 14.4 points and projector accuracy by 14.5 points over
fixed sparse training. Its encoder improves mean transfer accuracy across five
downstream datasets by 8.7 points. Its projector codes also improve
nearest-neighbor retrieval while using 12× less storage than dense JEPA codes.

<p align="center">
  <img src="assets/teaser.png" width="62%" alt="Encoder accuracy across projector sparsity on CIFAR-100">
</p>

Transfer and retrieval use models pretrained on CIFAR-100 with ResNet-18.
Transfer is the mean frozen linear-probe accuracy over DTD, CIFAR-10,
Flowers-102, Food-101, and Oxford-IIIT Pet. Retrieval uses the projector codes
directly.

| | Rectified LpJEPA, `mu=-2.5` | Rectified LpJEPA, `mu=0` | **S<sup>2</sup>-JEPA** |
| :-- | --: | --: | --: |
| Mean transfer accuracy (%) | 36.96 | 45.18 | **45.64** |
| kNN@10 retrieval on CIFAR-100 (%) | 22.60 | 36.73 | **39.07** |
| Bytes per image | 96.5 | 1024 | **87.9** |

The gains over fixed sparse training hold across datasets (CIFAR-100, STL-10,
ImageNet-100), backbones (ResNet, ViT), and optimizers (LARS, AdamW, SGD,
RMSProp).

## 🚀 Installation

```bash
git clone https://github.com/mbzuai-oryx/S2-JEPA.git
cd S2-JEPA
conda create -n s2jepa python=3.10 -y
conda activate s2jepa
pip install -r requirements.txt
```

The pinned environment uses PyTorch 2.6 and Lightning. Install the PyTorch
build for your accelerator first if the default wheel is not suitable for
your system.

## 📦 Data

CIFAR-100 and STL-10 use the standard torchvision directory layouts. Set
`data.train_path` and `data.val_path` in a configuration file, or pass the
paths as Hydra overrides.

ImageNet-100 uses the class list in
`solo/data/dataset_subset/imagenet100_classes.txt`. Create the subset from an
existing ImageNet directory with:

```bash
python tools/make_imagenet100.py /path/to/imagenet /path/to/imagenet100
```

The command creates symbolic links by default. Add `--copy` if the destination
filesystem does not support them.

## 🏋️ Training

The paper settings are provided as complete Hydra configurations:

```text
configs/cifar100_resnet18.yaml
configs/cifar100_vit_small.yaml
configs/stl10_resnet18.yaml
configs/imagenet100_resnet50.yaml
```

Run the CIFAR-100 ResNet-18 setting with:

```bash
python main_pretrain.py \
  --config-path configs \
  --config-name cifar100_resnet18 \
  data.train_path=/path/to/cifar100 \
  data.val_path=/path/to/cifar100 \
  checkpoint.dir=./checkpoints
```

Choose another file with `--config-name`. Other values can be changed with
standard Hydra overrides. Weights & Biases logging is disabled by default and
can be enabled with `wandb.enabled=true`.

The S<sup>2</sup>-JEPA settings are grouped under `method_kwargs.s2jepa`:
`pacing` (sparsity pacing), `curvature` (the per-epoch curvature estimate),
`magnitude` (magnitude correction), and `eligibility` (the two eligibility
checks). Their values match the constants table in the paper. Each run also
writes `s2jepa_history.json` with the per-epoch target mean, curvature,
update scale, and eligibility decisions.

Each run stores a checkpoint and `args.json`. Keep them together because the
evaluation scripts reconstruct the model from the saved configuration. The
implementation lives in `solo/methods/ar_jepa.py`; the `ar_jepa` method name
is retained for checkpoint compatibility.

## 🔎 Evaluation

`evaluate.py` extracts frozen encoder and projector representations, selects
the linear-probe learning rate and duration on a stratified split of the
training set, refits the selected probe on the full training set, and evaluates
once on the official test or validation split.

```bash
python evaluate.py \
  --checkpoint /path/to/checkpoint_directory \
  --train-path /path/to/training_data \
  --val-path /path/to/test_or_validation_data \
  --cache-dir ./feature_cache \
  --output results.json
```

The output reports frozen-probe accuracy, exact-zero sparsity, active
coordinates, cosine kNN retrieval, purity, and CSR storage.

Run the five transfer evaluations from the paper with:

```bash
python evaluate_transfer.py \
  --checkpoint /path/to/checkpoint_directory \
  --data-root /path/to/transfer_datasets \
  --output transfer_results.json
```

The transfer suite contains DTD, CIFAR-10, Flowers-102, Food-101, and
Oxford-IIIT Pet. Add `--download` to let torchvision download supported
datasets.

## 📂 Repository structure

```text
S2-JEPA/
├── main_pretrain.py          # training entry point
├── evaluate.py               # frozen-probe and representation evaluation
├── evaluate_transfer.py      # downstream transfer evaluation
├── configs/                  # paper training settings
├── solo/
│   ├── methods/ar_jepa.py    # S2-JEPA controller and training method
│   ├── methods/rectified_lpjepa.py
│   └── losses/rectified_lpjepa.py
├── s2jepa_eval/              # checkpoint loading, features, probes, and metrics
├── tools/make_imagenet100.py
├── tests/
├── LICENSES/                 # retained third-party license notices
└── assets/
```

## ✅ Verification

The release checks do not download data or start training:

```bash
python -m unittest discover -s tests -v
```

## ✏️ Citation

If you find S<sup>2</sup>-JEPA useful, please cite:

```bibtex
@inproceedings{venkatraman2027s2jepa,
  title     = {{S$^2$-JEPA}: Self-Sparsifying Representations in Joint-Embedding Predictive Architectures},
  author    = {Venkatraman, Shravan and Shaker, Abdelrahman M and Anwer, Rao Muhammad and
               Khan, Salman and Khan, Fahad Shahbaz},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## 🙏 Acknowledgements

This code builds on
[Rectified LpJEPA](https://github.com/YilunKuang/rectified-lp-jepa) and
[solo-learn](https://github.com/vturrisi/solo-learn). Their MIT notice is
retained in [`LICENSES/UPSTREAM_MIT.txt`](LICENSES/UPSTREAM_MIT.txt).

## License

S<sup>2</sup>-JEPA is released under the [Apache License 2.0](LICENSE).
Third-party components remain subject to their original licenses.

---

<p align="center">
  <a href="https://www.ival-mbzuai.com"><img src="assets/IVAL_logo.png" height="56" alt="IVL Lab"></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://github.com/mbzuai-oryx"><img src="assets/Oryx_logo.png" height="56" alt="MBZUAI Oryx"></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://mbzuai.ac.ae"><img src="assets/MBZUAI_logo.png" height="56" alt="MBZUAI"></a>
</p>
