# FusionITT: Dominance-Aware Multimodal Model for Financial Time-Series Forecasting

This repository contains a complete implementation of the FusionITT model from the paper "FusionITT: Dominance-Aware Multimodal Model for Financial Time-Series Forecasting".

## Overview

FusionITT is a multimodal deep learning framework that integrates:
- **Numerical time-series data** (price dynamics)
- **Visual chart patterns** (candlestick charts)
- **Textual news** (financial news and reports)

The key innovation is **dominance-aware fusion**: treating time-series as the dominant modality and conditionally aligning auxiliary modalities (text and images) through:
1. **Hyper-Representation Alignment Module (HRAM)**: Multi-scale, TS-guided cross-modal alignment
2. **Expert Fusion Transformer (EFT)**: Layer-wise modality-specific experts with routing control

## Architecture

```
Input: [Time Series, Images, Text]
  ↓
Foundation-Aware Encoders:
  - Patch-based TS tokenizer
  - Frozen ViT for charts
  - LLM with LoRA for news
  ↓
Token Compression (→ 8 tokens each)
  ↓
Modality Adapters
  ↓
HRAM (Hyper-Representation Alignment):
  - Multi-scale TS features (3 levels)
  - TS-guided cross-modal attention
  - Gated auxiliary signal injection
  ↓
Expert Fusion Transformer:
  - Modality-specific experts
  - TS-dominant routing gates
  ↓
Prediction Head
  ↓
Output: Next-period return direction
```

## Key Components

### 1. Foundation-Aware Modality Encoding
- **Time Series**: Patch tokenization + lightweight Transformer
- **Images**: Frozen ViT-Small + projection layer
- **Text**: Frozen LLama-3-8B + LoRA adapters

### 2. Hyper-Representation Alignment Module (HRAM)
- Builds multi-scale TS representations (low, middle, high-level)
- Performs TS-guided cross-attention with text and image modalities
- Uses TS-gates to suppress noisy auxiliary signals
- Constructs aligned hyper-representation

### 3. Expert Fusion Transformer (EFT)
- Maintains separate normalization and FFN experts for TS and hyper streams
- Cross-attention from TS queries to hyper keys/values
- Routing gates control injection of hyper information
- Preserves time-series dominance

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/fusionitt.git
cd fusionitt

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Project Structure

```
fusionitt/
├── fusionitt_model.py      # Main model implementation
├── data_utils.py            # Data preprocessing and dataset classes
├── train.py                 # Training script with rolling windows
├── evaluate.py              # Evaluation and portfolio backtesting
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Usage

### 1. Quick Start with Synthetic Data

```python
from fusionitt_model import FusionITT
import torch

# Initialize model
model = FusionITT(
    ts_input_dim=10,
    img_input_dim=768,
    text_input_dim=4096,
    hidden_dim=128,
    n_tokens=8,
    patch_size=5,
    lookback_window=40
)

# Dummy inputs
batch_size = 4
x_ts = torch.randn(batch_size, 40, 10)      # [batch, seq_len, features]
x_img = torch.randn(batch_size, 49, 768)    # [batch, patches, ViT_dim]
x_text = torch.randn(batch_size, 256, 4096) # [batch, tokens, LLM_dim]

# Forward pass
predictions = model(x_ts, x_img, x_text)
print(f"Predictions: {predictions.shape}")  # [batch, 1]
```

### 2. Training with Rolling Window Evaluation

```bash
python train.py
```

This will:
- Generate synthetic multimodal financial data
- Create rolling 24/6/6 month train/val/test windows
- Train separate models for each window
- Apply early stopping based on validation loss
- Save checkpoints and metrics

### 3. Evaluation and Portfolio Backtesting

```python
from evaluate import PortfolioSimulator
import numpy as np

# Load predictions and returns
predictions = np.random.rand(1000)
returns = np.random.randn(1000) * 0.02

# Simulate portfolio
simulator = PortfolioSimulator(transaction_cost=0.001)
metrics = simulator.simulate(predictions, returns)

print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
print(f"Annual Return: {metrics['net_return']:.2f}%")
print(f"Max Drawdown: {metrics['max_drawdown']:.2f}%")
```

### 4. Custom Data

To use your own financial data:

```python
from data_utils import FinancialMultimodalDataset, DataModule
import numpy as np

# Prepare your data
ts_data = np.load('your_timeseries.npy')       # [n_samples, n_features]
img_features = np.load('your_vit_features.npy') # [n_samples, 768]
text_features = np.load('your_llm_features.npy') # [n_samples, 4096]
targets = np.load('your_targets.npy')          # [n_samples]

# Create dataset
dataset = FinancialMultimodalDataset(
    ts_data=ts_data,
    img_features=img_features,
    text_features=text_features,
    targets=targets,
    lookback_window=40,
    forecast_horizon=7
)

# Create dataloader
from torch.utils.data import DataLoader
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
```

## Model Configuration

Key hyperparameters (from paper):

```python
config = {
    'lookback_window': 40,          # Historical window length
    'patch_size': 5,                # TS patch size
    'hidden_dim': 128,              # Unified hidden dimension
    'n_tokens': 8,                  # Compressed tokens per modality
    'n_alignment_layers': 3,        # HRAM alignment layers
    'n_fusion_layers': 2,           # EFT layers
    'n_heads': 4,                   # Attention heads (8 for HRAM)
    'dropout': 0.1,
    'learning_rate': 1e-4,
    'weight_decay': 1e-5,
    'batch_size': 16,
    'max_epochs': 100,
    'patience': 5                   # Early stopping patience
}
```

## Ablation Studies

The implementation includes ablation variants:

```python
from fusionitt_model import FusionITT_NoHRAM

# Model without HRAM (simple fusion)
model_no_hram = FusionITT_NoHRAM(...)
```

You can also modify the model to test:
- Removing TS-gates in HRAM
- Removing routing gates in EFT
- Removing modality adapters
- Using different guide modalities

## Performance Metrics

The model is evaluated using:

**Predictive Metrics:**
- Accuracy
- F1 Score
- AUC-ROC
- MSE

**Economic Metrics:**
- Annualized Return
- Sharpe Ratio
- Maximum Drawdown
- Volatility

## Rolling Window Evaluation

Following the paper's protocol:
- 36-month rolling windows
- 24 months training
- 6 months validation
- 6 months out-of-sample testing
- Windows advance monthly
- Models retrained at each step

## Feature Extraction (External)

The implementation expects pre-extracted features from:

1. **ViT (Vision Transformer)**:
   ```python
   # Pseudo-code for image feature extraction
   import timm
   vit = timm.create_model('vit_small_patch16_224', pretrained=True)
   vit.eval()
   features = vit.forward_features(images)  # [batch, 768]
   ```

2. **LLM with LoRA (Llama-3-8B)**:
   ```python
   # Pseudo-code for text feature extraction
   from transformers import AutoModel
   from peft import LoraConfig, get_peft_model
   
   llm = AutoModel.from_pretrained('meta-llama/Llama-3-8b')
   lora_config = LoraConfig(r=8, lora_alpha=16)
   llm = get_peft_model(llm, lora_config)
   features = llm(input_ids)['last_hidden_state']  # [batch, seq, 4096]
   ```

## Experimental Results (Paper)

On 20-year U.S. equity dataset:

**7-Day Forecasting:**
- Accuracy: 59.44%
- F1: 57.00
- AUC: 58.10
- MSE: 0.227

**30-Day Forecasting:**
- Accuracy: 63.02%
- F1: 57.70
- AUC: 58.85
- MSE: 0.223

**Portfolio Performance (30D):**
- Net Return: 17.08%
- Sharpe Ratio: 1.50
- Max Drawdown: 12.6%

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{fusionitt2026,
  title={FusionITT: Dominance-Aware Multimodal Model for Financial Time-Series Forecasting},
  author={Anonymous},
  booktitle={Conference},
  year={2026}
}
```

## License

This implementation is for research purposes. Please refer to the original paper for more details.

## Notes

- The current implementation uses **synthetic data** for demonstration
- For production use, you need to:
  1. Collect real financial data (CRSP, news APIs, etc.)
  2. Generate candlestick chart images
  3. Pre-extract ViT and LLM features
  4. Apply proper data alignment and cleaning
  
- The frozen ViT and LLM backbones are **external** to this implementation
- Only LoRA adapters are trained for the text encoder

## Troubleshooting

**Out of Memory:**
- Reduce `batch_size`
- Reduce `hidden_dim`
- Use gradient accumulation

**Poor Performance:**
- Check data alignment (dates match across modalities)
- Verify feature normalization
- Ensure sufficient training data
- Try different hyperparameters

**Slow Training:**
- Use GPU: `device = torch.device('cuda')`
- Reduce `n_samples` for testing
- Use fewer rolling windows

## Contact

For questions or issues, please open an issue on GitHub.
