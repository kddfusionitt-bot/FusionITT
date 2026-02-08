"""
Training script for FusionITT with rolling window evaluation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Tuple
from tqdm import tqdm
import json
from pathlib import Path

from fusionitt_model import FusionITT
from data_utils import (
    DataModule, 
    generate_synthetic_data,
    create_rolling_windows
)


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        
    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        
        return self.early_stop


class MetricTracker:
    """Track training and validation metrics"""
    def __init__(self):
        self.metrics = {
            'train_loss': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': [],
            'val_auc': []
        }
    
    def update(self, **kwargs):
        for key, value in kwargs.items():
            if key in self.metrics:
                self.metrics[key].append(value)
    
    def get_latest(self) -> Dict[str, float]:
        return {k: v[-1] if v else 0.0 for k, v in self.metrics.items()}
    
    def save(self, filepath: str):
        with open(filepath, 'w') as f:
            json.dump(self.metrics, f, indent=2)


def compute_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    """Compute evaluation metrics"""
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, mean_squared_error
    
    # Binary predictions
    pred_binary = (predictions > 0.5).astype(int)
    
    metrics = {
        'accuracy': accuracy_score(targets, pred_binary),
        'f1': f1_score(targets, pred_binary, zero_division=0),
        'auc': roc_auc_score(targets, predictions) if len(np.unique(targets)) > 1 else 0.5,
        'mse': mean_squared_error(targets, predictions)
    }
    
    return metrics


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device
) -> float:
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    n_batches = 0
    
    for batch in dataloader:
        # Move to device
        x_ts = batch['ts'].to(device)
        x_img = batch['img'].unsqueeze(1).expand(-1, 49, -1).to(device)  # Expand to patches
        x_text = batch['text'].unsqueeze(1).expand(-1, 256, -1).to(device)  # Expand to tokens
        targets = batch['target'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(x_ts, x_img, x_text)
        loss = criterion(outputs, targets)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, Dict[str, float]]:
    """Validate the model"""
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_targets = []
    n_batches = 0
    
    with torch.no_grad():
        for batch in dataloader:
            # Move to device
            x_ts = batch['ts'].to(device)
            x_img = batch['img'].unsqueeze(1).expand(-1, 49, -1).to(device)
            x_text = batch['text'].unsqueeze(1).expand(-1, 256, -1).to(device)
            targets = batch['target'].to(device)
            
            # Forward pass
            outputs = model(x_ts, x_img, x_text)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            n_batches += 1
            
            # Store predictions
            probs = torch.sigmoid(outputs)
            all_predictions.extend(probs.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    avg_loss = total_loss / n_batches
    
    # Compute metrics
    predictions = np.array(all_predictions).flatten()
    targets = np.array(all_targets).flatten()
    metrics = compute_metrics(predictions, targets)
    
    return avg_loss, metrics


def train_rolling_window(
    config: Dict,
    save_dir: str = './checkpoints'
) -> Dict[str, List[float]]:
    """
    Train with rolling window evaluation
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Generate synthetic data
    print("Generating synthetic data...")
    ts_data, img_feats, text_feats, targets = generate_synthetic_data(
        n_samples=config.get('n_samples', 10000)
    )
    
    # Create rolling windows
    windows = create_rolling_windows(
        {'ts': ts_data},
        train_months=config.get('train_months', 24),
        val_months=config.get('val_months', 6),
        test_months=config.get('test_months', 6)
    )
    
    print(f"Created {len(windows)} rolling windows")
    
    # Track results across windows
    all_results = {
        'window_idx': [],
        'val_acc': [],
        'val_f1': [],
        'val_auc': [],
        'val_mse': [],
        'test_acc': [],
        'test_f1': [],
        'test_auc': [],
        'test_mse': []
    }
    
    # Process each window
    for window_idx, window in enumerate(windows):
        print(f"\n{'='*60}")
        print(f"Window {window_idx + 1}/{len(windows)}")
        print(f"{'='*60}")
        
        # Create data module
        data_module = DataModule(
            ts_data=ts_data,
            img_features=img_feats,
            text_features=text_feats,
            targets=targets,
            batch_size=config.get('batch_size', 16),
            lookback_window=config.get('lookback_window', 40),
            forecast_horizon=config.get('forecast_horizon', 7)
        )
        
        # Create dataloaders
        train_loader = data_module.get_dataloader(window['train'], shuffle=True)
        val_loader = data_module.get_dataloader(window['val'], shuffle=False)
        test_loader = data_module.get_dataloader(window['test'], shuffle=False)
        
        # Initialize model
        model = FusionITT(
            ts_input_dim=config.get('ts_input_dim', 10),
            img_input_dim=config.get('img_input_dim', 768),
            text_input_dim=config.get('text_input_dim', 4096),
            hidden_dim=config.get('hidden_dim', 128),
            n_tokens=config.get('n_tokens', 8),
            patch_size=config.get('patch_size', 5),
            lookback_window=config.get('lookback_window', 40),
            n_alignment_layers=config.get('n_alignment_layers', 3),
            n_fusion_layers=config.get('n_fusion_layers', 2),
            n_heads=config.get('n_heads', 4),
            dropout=config.get('dropout', 0.1),
            output_dim=1
        ).to(device)
        
        # Loss and optimizer
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config.get('learning_rate', 1e-4),
            weight_decay=config.get('weight_decay', 1e-5)
        )
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.get('max_epochs', 100)
        )
        
        # Early stopping
        early_stopping = EarlyStopping(
            patience=config.get('patience', 5),
            min_delta=0.0
        )
        
        # Metric tracker
        tracker = MetricTracker()
        
        # Training loop
        best_val_loss = float('inf')
        best_model_state = None
        
        for epoch in range(config.get('max_epochs', 100)):
            # Train
            train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
            
            # Validate
            val_loss, val_metrics = validate(model, val_loader, criterion, device)
            
            # Update tracker
            tracker.update(
                train_loss=train_loss,
                val_loss=val_loss,
                val_acc=val_metrics['accuracy'],
                val_f1=val_metrics['f1'],
                val_auc=val_metrics['auc']
            )
            
            # Print progress
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{config.get('max_epochs', 100)} - "
                      f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                      f"Val Acc: {val_metrics['accuracy']:.4f}, "
                      f"Val F1: {val_metrics['f1']:.4f}, "
                      f"Val AUC: {val_metrics['auc']:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()
            
            # Learning rate scheduling
            scheduler.step()
            
            # Early stopping
            if early_stopping(val_loss):
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        # Load best model and evaluate on test set
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        
        test_loss, test_metrics = validate(model, test_loader, criterion, device)
        
        print(f"\nTest Results:")
        print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"  F1: {test_metrics['f1']:.4f}")
        print(f"  AUC: {test_metrics['auc']:.4f}")
        print(f"  MSE: {test_metrics['mse']:.4f}")
        
        # Store results
        all_results['window_idx'].append(window_idx)
        all_results['val_acc'].append(val_metrics['accuracy'])
        all_results['val_f1'].append(val_metrics['f1'])
        all_results['val_auc'].append(val_metrics['auc'])
        all_results['val_mse'].append(val_metrics['mse'])
        all_results['test_acc'].append(test_metrics['accuracy'])
        all_results['test_f1'].append(test_metrics['f1'])
        all_results['test_auc'].append(test_metrics['auc'])
        all_results['test_mse'].append(test_metrics['mse'])
        
        # Save window results
        tracker.save(save_dir / f'window_{window_idx}_metrics.json')
        torch.save(best_model_state, save_dir / f'window_{window_idx}_model.pt')
    
    # Compute overall statistics
    print(f"\n{'='*60}")
    print("Overall Results Across All Windows:")
    print(f"{'='*60}")
    for metric in ['test_acc', 'test_f1', 'test_auc', 'test_mse']:
        values = all_results[metric]
        print(f"{metric}: {np.mean(values):.4f} ± {np.std(values):.4f}")
    
    # Save overall results
    with open(save_dir / 'all_windows_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    
    return all_results


if __name__ == "__main__":
    # Configuration
    config = {
        # Data
        'n_samples': 10000,
        'train_months': 24,
        'val_months': 6,
        'test_months': 6,
        'lookback_window': 40,
        'forecast_horizon': 7,  # 7D prediction
        
        # Model
        'ts_input_dim': 10,
        'img_input_dim': 768,
        'text_input_dim': 4096,
        'hidden_dim': 128,
        'n_tokens': 8,
        'patch_size': 5,
        'n_alignment_layers': 3,
        'n_fusion_layers': 2,
        'n_heads': 4,
        'dropout': 0.1,
        
        # Training
        'batch_size': 16,
        'learning_rate': 1e-4,
        'weight_decay': 1e-5,
        'max_epochs': 100,
        'patience': 5
    }
    
    print("Starting FusionITT Training")
    print("Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    results = train_rolling_window(config, save_dir='./checkpoints')
    
    print("\nTraining completed!")
