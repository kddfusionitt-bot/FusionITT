"""
Data preprocessing and dataset class for FusionITT
Handles time series, images, and text modalities
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from PIL import Image
import io


class FinancialMultimodalDataset(Dataset):
    """
    Dataset for multimodal financial forecasting
    Combines time series, candlestick images, and news text
    """
    def __init__(
        self,
        ts_data: np.ndarray,
        img_features: np.ndarray,
        text_features: np.ndarray,
        targets: np.ndarray,
        lookback_window: int = 40,
        forecast_horizon: int = 7
    ):
        """
        Args:
            ts_data: [n_samples, n_features] - time series data
            img_features: [n_samples, img_feature_dim] - pre-extracted ViT features
            text_features: [n_samples, text_feature_dim] - pre-extracted LLM features
            targets: [n_samples] - binary labels (0/1 for down/up)
            lookback_window: number of historical timesteps
            forecast_horizon: prediction horizon in days
        """
        self.ts_data = ts_data
        self.img_features = img_features
        self.text_features = text_features
        self.targets = targets
        self.lookback_window = lookback_window
        self.forecast_horizon = forecast_horizon
        
        # Calculate valid indices
        self.valid_indices = self._get_valid_indices()
        
    def _get_valid_indices(self) -> List[int]:
        """Get valid sample indices with sufficient lookback"""
        n_samples = len(self.ts_data)
        valid = []
        for i in range(self.lookback_window, n_samples - self.forecast_horizon):
            valid.append(i)
        return valid
    
    def __len__(self) -> int:
        return len(self.valid_indices)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        actual_idx = self.valid_indices[idx]
        
        # Time series lookback window
        ts_window = self.ts_data[
            actual_idx - self.lookback_window:actual_idx
        ]
        
        # Image and text features at current timestep
        img_feat = self.img_features[actual_idx]
        text_feat = self.text_features[actual_idx]
        
        # Target at forecast horizon
        target = self.targets[actual_idx + self.forecast_horizon - 1]
        
        return {
            'ts': torch.FloatTensor(ts_window),
            'img': torch.FloatTensor(img_feat),
            'text': torch.FloatTensor(text_feat),
            'target': torch.FloatTensor([target])
        }


class TimeSeriesPreprocessor:
    """Preprocess numerical time series data"""
    def __init__(self, n_features: int = 10):
        self.n_features = n_features
        self.mean = None
        self.std = None
        
    def fit(self, data: np.ndarray, window: int = 252):
        """Fit rolling statistics"""
        # Use rolling mean/std for normalization
        df = pd.DataFrame(data)
        self.mean = df.rolling(window=window, min_periods=20).mean()
        self.std = df.rolling(window=window, min_periods=20).std()
        return self
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        """Apply z-score normalization"""
        if self.mean is None or self.std is None:
            raise ValueError("Must call fit() before transform()")
        
        df = pd.DataFrame(data)
        normalized = (df - self.mean) / (self.std + 1e-8)
        return normalized.fillna(0).values
    
    def fit_transform(self, data: np.ndarray, window: int = 252) -> np.ndarray:
        """Fit and transform in one step"""
        self.fit(data, window)
        return self.transform(data)


def create_target_labels(returns: np.ndarray, horizon: int = 7) -> np.ndarray:
    """
    Create binary labels for directional prediction
    Args:
        returns: array of returns
        horizon: forecast horizon
    Returns:
        binary labels (1 for positive return, 0 for negative)
    """
    future_returns = np.roll(returns, -horizon)
    labels = (future_returns > 0).astype(np.float32)
    return labels


def generate_synthetic_data(
    n_samples: int = 10000,
    n_ts_features: int = 10,
    img_feature_dim: int = 768,
    text_feature_dim: int = 4096
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic multimodal financial data for testing
    """
    # Time series with autocorrelation
    ts_data = np.zeros((n_samples, n_ts_features))
    for i in range(n_ts_features):
        ts_data[:, i] = np.cumsum(np.random.randn(n_samples) * 0.02)
    
    # Add some noise and normalization
    ts_data = (ts_data - ts_data.mean(axis=0)) / (ts_data.std(axis=0) + 1e-8)
    
    # Image features (simulated ViT embeddings)
    img_features = np.random.randn(n_samples, img_feature_dim).astype(np.float32)
    
    # Text features (simulated LLM embeddings)
    text_features = np.random.randn(n_samples, text_feature_dim).astype(np.float32)
    
    # Targets - based on future returns
    returns = ts_data[:, 0]  # Use first feature as returns
    targets = create_target_labels(returns, horizon=7)
    
    return ts_data, img_features, text_features, targets


def create_rolling_windows(
    data: Dict[str, np.ndarray],
    train_months: int = 24,
    val_months: int = 6,
    test_months: int = 6,
    days_per_month: int = 21
) -> List[Dict[str, Tuple[int, int]]]:
    """
    Create rolling window splits for walk-forward validation
    Returns list of dicts with train/val/test index ranges
    """
    total_days = len(data['ts'])
    train_days = train_months * days_per_month
    val_days = val_months * days_per_month
    test_days = test_months * days_per_month
    window_size = train_days + val_days + test_days
    
    windows = []
    current_start = 0
    
    while current_start + window_size <= total_days:
        train_end = current_start + train_days
        val_end = train_end + val_days
        test_end = val_end + test_days
        
        windows.append({
            'train': (current_start, train_end),
            'val': (train_end, val_end),
            'test': (val_end, test_end)
        })
        
        # Advance by 1 month
        current_start += days_per_month
    
    return windows


class DataModule:
    """Handles data loading and batch creation"""
    def __init__(
        self,
        ts_data: np.ndarray,
        img_features: np.ndarray,
        text_features: np.ndarray,
        targets: np.ndarray,
        batch_size: int = 16,
        lookback_window: int = 40,
        forecast_horizon: int = 7
    ):
        self.ts_data = ts_data
        self.img_features = img_features
        self.text_features = text_features
        self.targets = targets
        self.batch_size = batch_size
        self.lookback_window = lookback_window
        self.forecast_horizon = forecast_horizon
        
    def get_dataloader(
        self,
        indices: Tuple[int, int],
        shuffle: bool = False
    ) -> DataLoader:
        """Create dataloader for specified index range"""
        start_idx, end_idx = indices
        
        dataset = FinancialMultimodalDataset(
            ts_data=self.ts_data[start_idx:end_idx],
            img_features=self.img_features[start_idx:end_idx],
            text_features=self.text_features[start_idx:end_idx],
            targets=self.targets[start_idx:end_idx],
            lookback_window=self.lookback_window,
            forecast_horizon=self.forecast_horizon
        )
        
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=True
        )
    
    def collate_fn(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """Custom collate function to handle variable-length sequences"""
        # Since we're using pre-extracted features, this is straightforward
        ts_batch = torch.stack([item['ts'] for item in batch])
        
        # For img and text, we need to handle potentially variable dimensions
        # Assuming fixed dimensions from pre-extraction
        img_batch = torch.stack([item['img'] for item in batch])
        text_batch = torch.stack([item['text'] for item in batch])
        target_batch = torch.stack([item['target'] for item in batch])
        
        return {
            'ts': ts_batch,
            'img': img_batch,
            'text': text_batch,
            'target': target_batch
        }


# Feature extraction utilities (to be used with actual ViT and LLM)
class ImageFeatureExtractor:
    """Extract features from candlestick charts using ViT"""
    def __init__(self, model_name: str = 'vit_small_patch16_224'):
        # Placeholder - in practice, load a pretrained ViT
        # import timm
        # self.model = timm.create_model(model_name, pretrained=True)
        # self.model.eval()
        pass
    
    def extract(self, images: List[Image.Image]) -> np.ndarray:
        """Extract ViT features from images"""
        # Placeholder - in practice:
        # - Preprocess images
        # - Forward through frozen ViT
        # - Return CLS token or patch tokens
        return np.random.randn(len(images), 768).astype(np.float32)


class TextFeatureExtractor:
    """Extract features from news using LLM with LoRA"""
    def __init__(self, model_name: str = 'meta-llama/Llama-3-8b'):
        # Placeholder - in practice, load LLM with LoRA adapters
        # from transformers import AutoModel
        # self.model = AutoModel.from_pretrained(model_name)
        pass
    
    def extract(self, texts: List[str]) -> np.ndarray:
        """Extract LLM features from texts"""
        # Placeholder - in practice:
        # - Tokenize texts
        # - Forward through LLM with LoRA
        # - Return hidden states
        return np.random.randn(len(texts), 4096).astype(np.float32)


if __name__ == "__main__":
    # Test data generation and loading
    print("Generating synthetic data...")
    ts_data, img_feats, text_feats, targets = generate_synthetic_data(
        n_samples=5000
    )
    
    print(f"TS data shape: {ts_data.shape}")
    print(f"Image features shape: {img_feats.shape}")
    print(f"Text features shape: {text_feats.shape}")
    print(f"Targets shape: {targets.shape}")
    
    # Create dataset
    dataset = FinancialMultimodalDataset(
        ts_data=ts_data,
        img_features=img_feats,
        text_features=text_feats,
        targets=targets,
        lookback_window=40,
        forecast_horizon=7
    )
    
    print(f"\nDataset length: {len(dataset)}")
    
    # Test dataloader
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    batch = next(iter(dataloader))
    
    print(f"\nBatch shapes:")
    for key, val in batch.items():
        print(f"  {key}: {val.shape}")
