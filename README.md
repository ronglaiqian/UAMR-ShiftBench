# UAMR-ShiftBench

Official repository for **Underwater Acoustic Modulation Recognition Under Distribution Shift: A Tri-Modal Cross-Attention Framework and Unified Benchmark**.

This project provides the official implementation of **SCP-TriCA** and the evaluation protocol for **UAMR-ShiftBench**, a unified benchmark for robust underwater acoustic modulation recognition under distribution shift.

## Status

This repository is currently under preparation.

The code, model checkpoints, benchmark split information, and usage instructions will be released after the paper review process, subject to the publication and data-release policy.

## Overview

Underwater acoustic modulation recognition is challenging in practical deployment because models trained under controlled simulation settings often face distribution shifts caused by noise, propagation environments, communication parameters, and simulation-to-real mismatch.

UAMR-ShiftBench is designed to evaluate these challenges under a unified protocol. It includes:

- In-distribution evaluation
- Low-SNR evaluation
- Unseen-environment evaluation
- Unseen-communication-parameter evaluation
- Measured sea-trial evaluation

The proposed model, **SCP-TriCA**, is a tri-modal cross-attention framework that integrates:

- STFT time-frequency representations
- Cyclostationary representations
- P2/P4 higher-order statistical features

SCP-TriCA uses a hierarchical fusion strategy that first combines the two 2D modalities through bidirectional cross-attention and then injects the statistical modality through a sample-adaptive gate.

## Planned Release

The repository will be organized as follows:

```text
UAMR-ShiftBench/
├── configs/              # Experiment and benchmark configuration files
├── data/                 # Dataset preparation and split metadata
├── models/               # SCP-TriCA and baseline model definitions
├── scripts/              # Training, evaluation, and preprocessing scripts
├── tools/                # Utility scripts for analysis and visualization
├── checkpoints/          # Pretrained model checkpoints, if released
└── README.md
```

## Benchmark

UAMR-ShiftBench evaluates seven representative underwater acoustic waveform classes under a matched protocol. The benchmark is intended to support systematic comparison across different types of distribution shift rather than reporting only matched-condition accuracy.

Detailed dataset preparation instructions and evaluation scripts will be provided in the public release.

## Method

SCP-TriCA is designed to improve robustness by exploiting complementary information from three modalities:

- The STFT modality captures time-frequency energy structure and transient morphology.
- The cyclostationary modality emphasizes modulation-induced periodicity.
- The P2/P4 modality provides higher-order statistical cues that can remain discriminative when 2D representations are distorted.

The model uses a two-stage fusion design:

1. Bidirectional cross-attention between STFT and cyclostationary features.
2. Sample-adaptive gated refinement using P2/P4 statistical features.

## Results

On UAMR-ShiftBench, SCP-TriCA achieves strong performance under both simulated distribution shifts and measured sea-trial conditions.

Detailed tables, pretrained checkpoints, and reproduction scripts will be released with the public version of this repository.

## Citation

If you find this project useful, please cite our paper:

```bibtex
@article{uamrshiftbench2026,
  title   = {Underwater Acoustic Modulation Recognition Under Distribution Shift: A Tri-Modal Cross-Attention Framework and Unified Benchmark},
  author  = {First Author},
  journal = {Pattern Recognition},
  year    = {2026}
}
```

The citation information will be updated after publication.

## License

The license will be specified before the public release.

## Contact

For questions about this project, please open an issue after the repository becomes public.

