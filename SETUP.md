# FusionITT - Installation and Setup Guide

## Quick Setup

### 1. Install Python Environment

```bash
# Create a virtual environment (recommended)
python3 -m venv fusionitt_env
source fusionitt_env/bin/activate  # On Windows: fusionitt_env\Scripts\activate

# Upgrade pip
pip install --upgrade pip
```

### 2. Install Dependencies

```bash
# Install from requirements.txt
pip install -r requirements.txt

# Or install manually:
pip install torch>=2.0.0
pip install numpy>=1.24.0
pip install pandas>=2.0.0
pip install scikit-learn>=1.3.0
pip install scipy>=1.11.0
pip install matplotlib>=3.7.0
pip install tqdm>=4.65.0
```

### 3. Verify Installation

```bash
python demo.py
```

Expected output:
```
============================================================
FusionITT Model Demo
============================================================

============================================================
Demo 1: Model Forward Pass
============================================================

Model initialized with 1,234,567 parameters

Input shapes:
  Time series: torch.Size([4, 40, 10])
  Image features: torch.Size([4, 49, 768])
  Text features: torch.Size([4, 256, 4096])

Output shape: torch.Size([4, 1])
...

✓ Forward pass successful!
```

## File Structure

After setup, your directory should look like:

```
fusionitt/
├── fusionitt_model.py          # Core model (3.5KB)
├── data_utils.py                # Data handling (7KB)
├── train.py                     # Training script (9KB)
├── evaluate.py                  # Evaluation (6KB)
├── demo.py                      # Quick demo (4KB)
├── requirements.txt             # Dependencies
├── README.md                    # Main documentation
├── SETUP.md                     # This file
├── checkpoints/                 # Created during training
│   ├── window_0_model.pt
│   ├── window_0_metrics.json
│   └── ...
└── results/                     # Created during evaluation
    ├── rolling_window_metrics.png
    ├── comparison_table.csv
    └── ...
```

## Running the Code

### Option 1: Quick Demo (No Training)

```bash
python demo.py
```

This will:
- Initialize the model
- Run forward pass with dummy data
- Show intermediate shapes
- Test all components

### Option 2: Full Training

```bash
python train.py
```

This will:
- Generate synthetic data
- Create rolling windows (24/6/6 months)
- Train models for each window
- Save checkpoints and metrics
- Report final results

Training time: ~30 minutes (CPU), ~5 minutes (GPU)

### Option 3: Custom Configuration

Create a config file `config.json`:

```json
{
  "n_samples": 5000,
  "train_months": 12,
  "val_months": 3,
  "test_months": 3,
  "batch_size": 32,
  "hidden_dim": 256,
  "learning_rate": 0.0001
}
```

Then run:

```python
import json
from train import train_rolling_window

with open('config.json') as f:
    config = json.load(f)

results = train_rolling_window(config)
```

## Using Real Data

### 1. Prepare Time Series Data

```python
import pandas as pd
import numpy as np

# Load your data
df = pd.read_csv('your_stock_data.csv')

# Extract features
ts_data = df[['return', 'volume', 'volatility', ...]].values

# Normalize (rolling z-score)
from data_utils import TimeSeriesPreprocessor
preprocessor = TimeSeriesPreprocessor()
ts_data = preprocessor.fit_transform(ts_data, window=252)
```

### 2. Extract Image Features

```python
import timm
import torch
from PIL import Image

# Load pretrained ViT
model = timm.create_model('vit_small_patch16_224', pretrained=True)
model.eval()

# Extract features from candlestick charts
img_features = []
for chart_path in chart_paths:
    img = Image.open(chart_path)
    # Preprocess and forward through ViT
    features = model.forward_features(preprocess(img))
    img_features.append(features.detach().numpy())

img_features = np.array(img_features)
```

### 3. Extract Text Features

```python
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model

# Load LLM with LoRA
model_name = 'meta-llama/Llama-3-8b'
tokenizer = AutoTokenizer.from_pretrained(model_name)
llm = AutoModel.from_pretrained(model_name)

# Add LoRA adapters
lora_config = LoraConfig(r=8, lora_alpha=16, target_modules=['q_proj', 'v_proj'])
llm = get_peft_model(llm, lora_config)

# Extract features
text_features = []
for news_text in news_texts:
    inputs = tokenizer(news_text, return_tensors='pt', max_length=256, truncation=True)
    outputs = llm(**inputs)
    features = outputs.last_hidden_state.mean(dim=1)  # Pool over sequence
    text_features.append(features.detach().numpy())

text_features = np.array(text_features)
```

### 4. Train the Model

```python
from fusionitt_model import FusionITT
from data_utils import DataModule
import torch

# Create data module
data_module = DataModule(
    ts_data=ts_data,
    img_features=img_features,
    text_features=text_features,
    targets=targets,
    batch_size=16
)

# Initialize model
model = FusionITT(
    ts_input_dim=ts_data.shape[1],
    img_input_dim=img_features.shape[1],
    text_input_dim=text_features.shape[1]
)

# Train
# ... (see train.py for full training loop)
```

## Troubleshooting

### Issue: CUDA Out of Memory

**Solution 1**: Reduce batch size
```python
config['batch_size'] = 8  # or 4
```

**Solution 2**: Reduce model size
```python
config['hidden_dim'] = 64
config['n_tokens'] = 4
```

**Solution 3**: Use gradient accumulation
```python
accumulation_steps = 4
for i, batch in enumerate(dataloader):
    loss = compute_loss(batch)
    loss = loss / accumulation_steps
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### Issue: Slow Training

**Solution 1**: Use GPU
```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
```

**Solution 2**: Use mixed precision
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

with autocast():
    output = model(x_ts, x_img, x_text)
    loss = criterion(output, target)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

**Solution 3**: Reduce data size for testing
```python
config['n_samples'] = 1000  # Instead of 10000
```

### Issue: Poor Performance

**Checklist**:
- [ ] Data is properly normalized
- [ ] No data leakage (future information in training)
- [ ] Sufficient training data (>1000 samples)
- [ ] Learning rate not too high (try 1e-5 to 1e-3)
- [ ] Model not too small (hidden_dim >= 128)

**Debug steps**:
```python
# Check data statistics
print(f"TS mean: {ts_data.mean():.4f}, std: {ts_data.std():.4f}")
print(f"Target distribution: {np.bincount(targets.astype(int))}")

# Check for NaN
assert not np.isnan(ts_data).any()
assert not np.isnan(img_features).any()
assert not np.isnan(text_features).any()

# Monitor training
from tqdm import tqdm
for epoch in tqdm(range(num_epochs)):
    # ... training
    print(f"Epoch {epoch}: Loss={loss:.4f}, Acc={acc:.4f}")
```

### Issue: Import Errors

**Solution**: Ensure all files are in the same directory
```bash
ls -la
# Should show:
# fusionitt_model.py
# data_utils.py
# train.py
# etc.
```

## Advanced Usage

### Custom Loss Function

```python
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * bce_loss
        return focal_loss.mean()

# Use in training
criterion = FocalLoss()
```

### Learning Rate Warmup

```python
from torch.optim.lr_scheduler import LambdaLR

def warmup_lambda(epoch):
    warmup_epochs = 10
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    return 1.0

scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)
```

### Multi-GPU Training

```python
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs")
    model = nn.DataParallel(model)
```

## Performance Benchmarks

Hardware configurations and expected performance:

| Hardware | Batch Size | Time/Epoch | Memory |
|----------|-----------|------------|--------|
| CPU (8 cores) | 16 | ~5 min | 4 GB |
| GPU (RTX 3090) | 32 | ~30 sec | 12 GB |
| GPU (V100) | 64 | ~20 sec | 16 GB |

## Next Steps

1. **Understand the Model**: Read `fusionitt_model.py` and `README.md`
2. **Run Demo**: Execute `python demo.py`
3. **Train on Synthetic Data**: Run `python train.py`
4. **Prepare Real Data**: Follow "Using Real Data" section
5. **Evaluate Results**: Use `evaluate.py` for backtesting

## Support

For issues:
1. Check this SETUP.md
2. Read the code comments
3. Review the paper
4. Open a GitHub issue

## References

- Paper: "FusionITT: Dominance-Aware Multimodal Model for Financial Time-Series Forecasting"
- PyTorch Documentation: https://pytorch.org/docs/
- Transformers Library: https://huggingface.co/docs/transformers/
