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

## 📁 Project Structure

```
BrainFormer-EEG/
├── efficient_encoder.py       # Advanced multi-stream EEG encoder
├── atm_encoder.py             # ATMS model implementation
├── nice_adapter.py            # NICE baseline adapter
├── ATMS_retrieval.py          # Main training and evaluation script
├── eegdatasets_leaveone.py    # EEG dataset loader with leave-one-out support
├── analysis_attention.py      # Attention analysis utilities
├── superclass_map.json        # Class hierarchy mapping
└── requirements.txt           # Python dependencies
```

## 🔧 Usage

### Quick Start

#### Within-Subject Training
```bash
# Train EfficientEncoder with frequency stream on subject 8
python ATMS_retrieval.py --encoder_type EfficientEncoder --use_frequency_stream --subject sub-08 --insubject True

# Train with true FFT-based frequency processing
python ATMS_retrieval.py --use_true_frequency --subject sub-08 --n_fft 64 --hop_length 32
```

#### Cross-Subject Evaluation
```bash
# Cross-subject evaluation using ATMS
python ATMS_retrieval.py --encoder_type ATMS --insubject False

# Cross-subject with EfficientEncoder (simplified configuration)
python ATMS_retrieval.py --encoder_type EfficientEncoder --use_frequency_stream --insubject False
```

### Advanced Configuration

#### Multi-Stream Fusion
```bash
# Temporal + Frequency streams with enhanced fusion
python ATMS_retrieval.py --use_temporal_stream --use_frequency_stream --use_fusion_module

# True frequency + Pseudo frequency hybrid
python ATMS_retrieval.py --use_frequency_stream --use_true_frequency --use_fusion_module
```

#### Ablation Studies
```bash
# Temporal stream only
python ATMS_retrieval.py --use_temporal_stream

# Frequency stream only  
python ATMS_retrieval.py --use_frequency_stream

# Baseline (patch embedding only)
python ATMS_retrieval.py
```

## 📈 Experimental Results

### Within-Subject Performance
- **200-way retrieval**: EfficientEncoder achieves superior performance with frequency streams
- **2-way classification**: All models show robust binary classification capabilities
- **Attention patterns**: Clear diagonal concentration in frequency attention heads

### Cross-Subject Challenges
- **Domain gap**: Significant performance drop across subjects due to physiological differences
- **ATMS advantage**: Better cross-subject generalization through unified attention mechanisms
- **Regularization importance**: Subject embedding regularization crucial for generalization

## 🔬 Key Technical Innovations

### 1. Dual-Stream Processing
```python
# Temporal stream: Sequential pattern modeling
temporal_feat = self.temporal_layers(patch_embeds)

# Frequency stream: Spectral pattern attention
frequency_feat = self.frequency_attention(patch_embeds)




## 📊 Evaluation Metrics

- **Top-1 Accuracy**: Primary classification metric
- **Top-5 Accuracy**: Retrieval performance indicator  
- **k-Way Classification**: Multi-class discrimination capability
- **Attention Concentration**: Diagonal attention analysis
- **t-SNE Visualization**: Embedding space analysis

## 🎯 Applications

- **Brain-Computer Interfaces**: Real-time visual image decoding
- **Neuroscience Research**: Understanding visual processing mechanisms
- **Medical Diagnosis**: EEG-based cognitive assessment
- **Accessibility Technology**: Thought-controlled interfaces


找到具有 1 个许可证类型的类似代码
