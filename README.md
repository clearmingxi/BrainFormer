# BrainFormer-EEG: Advanced Neural Architectures for EEG-based Visual Decoding

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/release/python-380/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

BrainFormer-EEG is a comprehensive framework for EEG-based visual image decoding using state-of-the-art neural architectures. This repository implements multiple encoder architectures with extensive ablation studies for both within-subject and cross-subject brain-computer interface tasks.

## 🚀 Key Features

### Multi-Architecture Support
- **EfficientEEGEncoder**: Advanced multi-stream architecture with temporal and frequency processing


### Advanced Frequency Processing
- **Pseudo-Frequency Stream**: Learnable frequency position encoding on spatial-temporal patches
- **True Frequency Stream**: FFT-based genuine frequency domain processing with multi-scale analysis
- **Hybrid Processing**: Seamless fusion of temporal and frequency representations

### Comprehensive Evaluation Framework
- **Within-Subject**: Subject-specific model training and evaluation
- **Cross-Subject**: Leave-one-subject-out cross-validation for generalization assessment
- **Multi-Way Classification**: Support for 2-way, 4-way, 10-way, 50-way, 100-way, and 200-way retrieval tasks
- **Attention Visualization**: In-depth analysis of attention patterns and concentration metrics

## 📊 Architecture Comparison

| Model | Architecture | Key Innovation | Best Use Case |
|-------|-------------|----------------|---------------|
| **EfficientEEGEncoder** | Multi-stream Transformer | Dual temporal/frequency processing + adaptive fusion | Within-subject high accuracy |
| **ATMS** | iTransformer + Subject Embedding | Cross-subject attention mechanism | Cross-subject generalization |
| **NICE** | CNN + Residual Projection | Simple yet effective baseline | Computational efficiency |

## 🛠️ Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/BrainFormer-EEG.git
cd BrainFormer-EEG

# Create conda environment
conda create -n eeg_env python=3.8
conda activate eeg_env

# Install dependencies
pip install torch torchvision torchaudio
pip install einops scipy scikit-learn matplotlib seaborn
pip install wandb open-clip-torch braindecode
```

找到具有 1 个许可证类型的类似代码
