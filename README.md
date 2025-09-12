# BrainFormer-EEG: Advanced Neural Architectures for EEG-based Visual Decoding

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/release/python-380/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

BrainFormer-EEG is a comprehensive framework for EEG-based visual image decoding using state-of-the-art neural architectures. This repository implements multiple encoder architectures with extensive ablation studies for both within-subject and cross-subject brain-computer interface tasks.

## 🚀 Key Features

### Multi-Architecture Support
- **EfficientEEGEncoder**: Advanced multi-stream architecture with temporal and frequency processing
- **ATMS (Attention-based Multi-Subject)**: iTransformer-based encoder with subject-aware attention
- **NICE Adapter**: Faithful reproduction of the NICE baseline model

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

# Adaptive fusion
final_features = self.feature_fusion([temporal_feat, frequency_feat])
```

### 2. True Frequency Processing
```python
# FFT-based frequency domain transformation
for c in range(n_channels):
    fft_result = torch.fft.rfft(eeg_data[:, c, :], n=n_fft)
    magnitude = torch.abs(fft_result)
    frequency_features.append(magnitude)
```

### 3. Cross-Subject Regularization
```python
# Universal embedding regularization
universal_embedding = subject_embedding.weight[-1]
train_embeddings = subject_embedding.weight[:-1]
reg_loss = F.mse_loss(universal_embedding, train_embeddings.mean(dim=0))
```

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

## 📚 Citation

If you use this code in your research, please cite:

```bibtex
@misc{brainformer-eeg-2024,
  title={BrainFormer-EEG: Advanced Neural Architectures for EEG-based Visual Decoding},
  author={Your Name},
  year={2024},
  howpublished={\url{https://github.com/yourusername/BrainFormer-EEG}}
}
```

## 🤝 Contributing

We welcome contributions! Please see our contributing guidelines for details.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Thanks to the EEG research community for open datasets
- Built upon PyTorch and Transformers ecosystem
- Inspired by recent advances in multimodal learning

## 📞 Contact

- **Issues**: Please use GitHub Issues for bug reports and feature requests
- **Email**: [your.email@example.com](mailto:your.email@example.com)
- **Twitter**: [@yourusername](https://twitter.com/yourusername)

---

⭐ **Star this repository if you find it helpful!** ⭐

找到具有 1 个许可证类型的类似代码
