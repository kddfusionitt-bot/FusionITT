"""
Evaluation and portfolio backtesting for FusionITT
"""

import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from pathlib import Path
import json

from fusionitt_model import FusionITT
from data_utils import DataModule


class PortfolioSimulator:
    """
    Simulate long-short portfolio based on model predictions
    """
    def __init__(
        self,
        transaction_cost: float = 0.001,  # 10 bps
        rebalance_frequency: int = 1  # Daily rebalancing
    ):
        self.transaction_cost = transaction_cost
        self.rebalance_frequency = rebalance_frequency
        
    def simulate(
        self,
        predictions: np.ndarray,
        returns: np.ndarray,
        dates: np.ndarray = None
    ) -> Dict[str, float]:
        """
        Run portfolio simulation
        
        Args:
            predictions: [n_samples] - predicted probabilities
            returns: [n_samples] - actual returns
            dates: [n_samples] - optional dates for each sample
            
        Returns:
            Dictionary of portfolio metrics
        """
        n_samples = len(predictions)
        
        # Rank predictions and create long-short positions
        # Top 20% long, bottom 20% short
        n_long = int(n_samples * 0.2)
        n_short = int(n_samples * 0.2)
        
        sorted_indices = np.argsort(predictions)
        short_indices = sorted_indices[:n_short]
        long_indices = sorted_indices[-n_long:]
        
        # Initialize portfolio weights
        weights = np.zeros(n_samples)
        weights[long_indices] = 1.0 / n_long
        weights[short_indices] = -1.0 / n_short
        
        # Calculate portfolio returns
        gross_returns = weights * returns
        
        # Account for transaction costs
        turnover = np.abs(weights).sum()
        net_returns = gross_returns - turnover * self.transaction_cost
        
        # Compute performance metrics
        cumulative_return = (1 + net_returns).prod() - 1
        annualized_return = (1 + cumulative_return) ** (252 / n_samples) - 1
        
        volatility = net_returns.std() * np.sqrt(252)
        sharpe_ratio = annualized_return / volatility if volatility > 0 else 0
        
        # Maximum drawdown
        cumulative = (1 + net_returns).cumprod()
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        return {
            'net_return': annualized_return * 100,  # Percentage
            'volatility': volatility * 100,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': abs(max_drawdown) * 100,
            'cumulative_return': cumulative_return * 100
        }


def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get model predictions and targets
    """
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch in dataloader:
            x_ts = batch['ts'].to(device)
            x_img = batch['img'].unsqueeze(1).expand(-1, 49, -1).to(device)
            x_text = batch['text'].unsqueeze(1).expand(-1, 256, -1).to(device)
            targets = batch['target'].to(device)
            
            outputs = model(x_ts, x_img, x_text)
            probs = torch.sigmoid(outputs)
            
            all_predictions.extend(probs.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    predictions = np.array(all_predictions).flatten()
    targets = np.array(all_targets).flatten()
    
    return predictions, targets


def regime_analysis(
    predictions: np.ndarray,
    returns: np.ndarray,
    dates: pd.DatetimeIndex,
    regime_definitions: Dict[str, Tuple[str, str]]
) -> Dict[str, Dict[str, float]]:
    """
    Analyze performance across different market regimes
    
    Args:
        predictions: model predictions
        returns: actual returns
        dates: dates for each sample
        regime_definitions: dict mapping regime name to (start_date, end_date)
        
    Returns:
        Performance metrics for each regime
    """
    simulator = PortfolioSimulator()
    regime_results = {}
    
    for regime_name, (start_date, end_date) in regime_definitions.items():
        # Filter data for regime
        mask = (dates >= start_date) & (dates <= end_date)
        regime_preds = predictions[mask]
        regime_returns = returns[mask]
        
        if len(regime_preds) > 0:
            metrics = simulator.simulate(regime_preds, regime_returns)
            regime_results[regime_name] = metrics
        else:
            regime_results[regime_name] = None
    
    return regime_results


def ablation_study(
    config: Dict,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device
) -> Dict[str, Dict[str, float]]:
    """
    Run ablation study on model components
    """
    from fusionitt_model import FusionITT, FusionITT_NoHRAM
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    
    results = {}
    
    # Full model
    print("Evaluating full FusionITT model...")
    model = FusionITT(**config).to(device)
    predictions, targets = evaluate_model(model, test_loader, device)
    
    results['full_model'] = {
        'accuracy': accuracy_score(targets, (predictions > 0.5).astype(int)),
        'f1': f1_score(targets, (predictions > 0.5).astype(int), zero_division=0),
        'auc': roc_auc_score(targets, predictions) if len(np.unique(targets)) > 1 else 0.5
    }
    
    # Model without HRAM
    print("Evaluating without HRAM...")
    model_no_hram = FusionITT_NoHRAM(**config).to(device)
    predictions, targets = evaluate_model(model_no_hram, test_loader, device)
    
    results['no_hram'] = {
        'accuracy': accuracy_score(targets, (predictions > 0.5).astype(int)),
        'f1': f1_score(targets, (predictions > 0.5).astype(int), zero_division=0),
        'auc': roc_auc_score(targets, predictions) if len(np.unique(targets)) > 1 else 0.5
    }
    
    return results


def statistical_tests(
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    targets: np.ndarray
) -> Dict[str, float]:
    """
    Perform statistical significance tests between two models
    """
    from scipy import stats
    
    # Compute losses
    mse_a = ((predictions_a - targets) ** 2).mean()
    mse_b = ((predictions_b - targets) ** 2).mean()
    
    # Diebold-Mariano test statistic
    loss_diff = (predictions_a - targets) ** 2 - (predictions_b - targets) ** 2
    dm_stat = loss_diff.mean() / (loss_diff.std() / np.sqrt(len(loss_diff)))
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    
    return {
        'mse_a': mse_a,
        'mse_b': mse_b,
        'dm_statistic': dm_stat,
        'p_value': p_value
    }


def visualize_results(
    results: Dict,
    save_dir: str = './results'
):
    """
    Create visualizations of results
    """
    import matplotlib.pyplot as plt
    
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    
    # Plot metrics over rolling windows
    if 'window_idx' in results:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        metrics = ['test_acc', 'test_f1', 'test_auc', 'test_mse']
        titles = ['Accuracy', 'F1 Score', 'AUC', 'MSE']
        
        for ax, metric, title in zip(axes.flat, metrics, titles):
            ax.plot(results['window_idx'], results[metric], marker='o')
            ax.set_xlabel('Window Index')
            ax.set_ylabel(title)
            ax.set_title(f'{title} Across Rolling Windows')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_dir / 'rolling_window_metrics.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"Visualizations saved to {save_dir}")


def create_results_table(
    results: Dict[str, Dict[str, float]],
    save_path: str = './results/comparison_table.csv'
):
    """
    Create comparison table for different models/configurations
    """
    df = pd.DataFrame(results).T
    df = df.round(4)
    
    Path(save_path).parent.mkdir(exist_ok=True, parents=True)
    df.to_csv(save_path)
    
    print(f"\nResults Table:")
    print(df.to_string())
    print(f"\nTable saved to {save_path}")


if __name__ == "__main__":
    # Example usage
    print("Portfolio Simulation Example")
    
    # Generate synthetic predictions and returns
    np.random.seed(42)
    n_samples = 1000
    predictions = np.random.rand(n_samples)
    returns = np.random.randn(n_samples) * 0.02  # 2% daily volatility
    
    # Run simulation
    simulator = PortfolioSimulator(transaction_cost=0.001)
    metrics = simulator.simulate(predictions, returns)
    
    print("\nPortfolio Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    
    # Regime analysis example
    dates = pd.date_range('2020-01-01', periods=n_samples, freq='D')
    regime_definitions = {
        'COVID_CRASH': ('2020-01-01', '2020-06-30'),
        'RECOVERY': ('2020-07-01', '2021-12-31'),
        'RECENT': ('2022-01-01', '2022-09-30')
    }
    
    regime_results = regime_analysis(predictions, returns, dates, regime_definitions)
    
    print("\nRegime Analysis:")
    for regime, metrics in regime_results.items():
        if metrics:
            print(f"\n{regime}:")
            for key, value in metrics.items():
                print(f"  {key}: {value:.4f}")
