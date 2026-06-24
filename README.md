# UAMR-ShiftBench

Official repository for **UAMR-ShiftBench** and **SCP-TriCA**, accompanying the paper currently submitted to **IEEE Transactions on Image Processing (TIP)**:

> Heterogeneous 2D/1D Signal Representation Fusion for Underwater Acoustic Modulation Recognition Under Distribution Shift

The preprint is available on [arXiv](https://arxiv.org/abs/2606.23702).

UAMR-ShiftBench is a benchmark for underwater acoustic modulation recognition under distribution shift. It covers in-distribution testing, low-SNR shift, unseen propagation environments, unseen communication parameters, and measured sea-trial evaluation under a unified seven-class protocol.

SCP-TriCA is a tri-modal cross-attention model that fuses:

- STFT time-frequency maps
- cyclostationary maps
- P2/P4 second- and fourth-order power spectra

The current release provides the SCP-TriCA inference code and a trained checkpoint. The dataset, preprocessing code, training code, and additional benchmark assets will be released after the related paper/data release process is completed.

## News

- Initial public release: inference code, model definition, and trained SCP-TriCA checkpoint.
- Dataset release: coming later.

## Repository Contents

```text
.
|-- assets/
|   `-- scp_trica_framework.png  # SCP-TriCA framework figure shown in README
|-- model/
|   |-- modelpt.z01              # split checkpoint archive
|   `-- modelpt.zip              # split checkpoint archive entry
|-- tools/
|   `-- prepare_public_dataset.py  # local data release preparation helper
|-- infer_csv.py              # CSV-based inference script
|-- scp_trica_model.py        # SCP-TriCA model definition
|-- requirements.txt          # minimal runtime dependencies
`-- README.md
```

## Benchmark Overview

The label space contains seven waveform classes:

| Label | Class |
| ----: | ----- |
|     0 | 2FSK  |
|     1 | 4FSK  |
|     2 | BPSK  |
|     3 | QPSK  |
|     4 | OFDM  |
|     5 | CW    |
|     6 | LFM   |

The benchmark protocol includes:

| Split     | Meaning                                                     |
| --------- | ----------------------------------------------------------- |
| D1        | in-distribution test set                                    |
| D2        | low-SNR test set                                            |
| D3        | unseen-environment test set                                 |
| D4        | unseen-communication-parameter test set                     |
| Sea-trial | measured shallow-water data collected in March and November |

Main benchmark settings in the paper:

- Sampling rate: 128 kHz
- Signal duration: about 3 s; SCP-TriCA uses 1 s segments
- Frequency coverage: 0.8 to 25 kHz
- Simulated distribution shifts: low SNR, unseen environment, unseen communication parameters
- Measured sea-trial subsets: March and November shallow-water recordings in the South China Sea

## Model Overview

<p align="center">
  <img src="assets/scp_trica_framework.png" width="900" alt="SCP-TriCA framework">
</p>

SCP-TriCA performs hierarchical fusion of heterogeneous signal representations:

1. The STFT and cyclostationary branches extract 2D tokens with independent CNN-transformer encoders.
2. The two 2D branches exchange information through bidirectional cls-guided cross-attention.
3. The fused 2D representation queries the P2/P4 token sequence.
4. A sample-adaptive selective gate controls how much P2/P4 statistical evidence is injected before classification.

The inference model is implemented in `scp_trica_model.py` as `Stage2SelectiveGateClassifier`.

## Installation

The runtime dependencies were identified from the code imports and pinned from the local `SigTypeClassify` environment. The tested environment uses Python 3.10.18 and PyTorch 2.8.0 with CUDA 12.8.

Create a Python environment and install the requirements:

```bash
pip install -r requirements.txt
```

If you need a CPU-only or different CUDA build of PyTorch, install the matching PyTorch package first, then install the remaining packages listed in `requirements.txt`. CUDA is used automatically when available; otherwise inference runs on CPU.

## Checkpoint

The trained checkpoint is provided as a split ZIP archive under:

```text
model/modelpt.z01
model/modelpt.zip
```

Both archive parts are required. Before running inference, extract `model/modelpt.zip` with a ZIP tool that supports split archives, such as 7-Zip or WinRAR. The extracted checkpoint should be:

```text
model/scp_trica_best.pt
```

The raw `.pt` file is not tracked directly because it is large; it is reconstructed locally from the split archive.

## Input CSV Format

Inference is driven by CSV manifest files. Each row represents one sample and must contain the following columns:

| Column            | Description                                                             |
| ----------------- | ----------------------------------------------------------------------- |
| `stft_224_path` | path to a 224 x 224 STFT feature file (`.npy` or `.mat`)            |
| `cyc_path`      | path to a 224 x 224 cyclostationary feature file (`.npy` or `.mat`) |
| `p2_1024_path`  | path to a 1024-point P2 feature file (`.npy` or `.mat`)             |
| `p4_1024_path`  | path to a 1024-point P4 feature file (`.npy` or `.mat`)             |
| `label`         | integer class label from 0 to 6                                         |

Optional columns are used only for reporting:

| Column                                     | Description                                  |
| ------------------------------------------ | -------------------------------------------- |
| `class_name`                             | class name string                            |
| `SNR` or `snr`                         | signal-to-noise ratio metadata, if available |
| `filename`, `stem`, or `public_stem` | sample identifier                            |
| `signal_path` or `mat_path`            | original or released waveform path           |

Feature conventions:

- STFT input must be a 224 x 224 array.
- Cyclostationary input should be a 224 x 224 array in `cyc_path`.
- For legacy `feat_mat` inputs, `feat5` may have shape `(5, 224, 224)` or `(224, 224, 5)`.
- The legacy cyclostationary index is `3`, corresponding to `Img224` in the current preprocessing convention.
- P2 and P4 inputs must each be 1024-point vectors.

## Run Inference

### Option 1: use a dataset directory

If a directory contains the default CSV files:

```text
labels_D1_test.csv
labels_D2.csv
labels_D3.csv
labels_D4.csv
```

run:

```bash
python infer_csv.py \
  --dataset-dir /path/to/dataset \
  --checkpoint model/scp_trica_best.pt \
  --output-dir /path/to/run_dir
```

By default, this evaluates `D1 D2 D3 D4`.

### Option 2: pass CSV files explicitly

```bash
python infer_csv.py \
  --csv D1=/path/to/labels_D1_test.csv D2=/path/to/labels_D2.csv \
  --checkpoint model/scp_trica_best.pt \
  --output-dir /path/to/run_dir
```

Useful options:

```bash
python infer_csv.py --help
```

Common arguments:

| Argument          | Description                                                                    |
| ----------------- | ------------------------------------------------------------------------------ |
| `--checkpoint`  | checkpoint path, default:`model/scp_trica_best.pt`                           |
| `--dataset-dir` | directory containing the default D1-D4 CSV files                               |
| `--csv`         | explicit CSV paths or `NAME=path` pairs                                      |
| `--datasets`    | subset names to run when using `--dataset-dir`                               |
| `--output-dir`  | output directory                                                               |
| `--batch-size`  | inference batch size                                                           |
| `--device`      | `cuda`, `cpu`, or another PyTorch device string                            |
| `--path-root`   | optional root used to resolve relative feature paths in CSV files              |
| `--cyc-index`   | legacy index inside `feat5` when using old `feat_mat` CSVs, default: `3` |

## Data Release

The dataset is not included in this initial release. We plan to release the benchmark data, and additional documentation after the related paper/data release process is completed.

Until then, this repository is intended to provide:

- the public SCP-TriCA model implementation
- the trained checkpoint
- the exact inference interface used for CSV-based benchmark evaluation

## Citation

If you use UAMR-ShiftBench, SCP-TriCA, the released checkpoint, or related assets in your research, please cite the arXiv preprint:

```bibtex
@misc{qian2026heterogeneous,
  title         = {Heterogeneous 2D/1D Signal Representation Fusion for Underwater Acoustic Modulation Recognition Under Distribution Shift},
  author        = {Ronglai Qian and Liang An and Xiaoyan Wang and Qing Fan and Ziwei Huang and Yang Ye},
  year          = {2026},
  eprint        = {2606.23702},
  archivePrefix = {arXiv},
  primaryClass  = {eess.AS},
  url           = {https://arxiv.org/abs/2606.23702}
}
```
