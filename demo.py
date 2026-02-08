"""
Simple demo script to test FusionITT model
"""

import torch
import numpy as np
from fusionitt_model import FusionITT
from data_utils import generate_synthetic_data, FinancialMultimodalDataset
from torch.utils.data import DataLoader


def demo_model_forward():
    """Demonstrate model forward pass"""
    print("="*60)
    print("Demo 1: Model Forward Pass")
    print("="*60)
    
    # Initialize model
    model = FusionITT(
        ts_input_dim=10,
        img_input_dim=768,
        text_input_dim=4096,
        hidden_dim=128,
        n_tokens=8,
        patch_size=5,
        lookback_window=40,
        n_alignment_layers=3,
        n_fusion_layers=2,
        n_heads=4,
        dropout=0.1,
        output_dim=1
    )
    
    print(f"\nModel initialized with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create dummy batch
    batch_size = 4
    x_ts = torch.randn(batch_size, 40, 10)
    x_img = torch.randn(batch_size, 49, 768)
    x_text = torch.randn(batch_size, 256, 4096)
    
    print(f"\nInput shapes:")
    print(f"  Time series: {x_ts.shape}")
    print(f"  Image features: {x_img.shape}")
    print(f"  Text features: {x_text.shape}")
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        output = model(x_ts, x_img, x_text)
    
    print(f"\nOutput shape: {output.shape}")
    print(f"Output values (logits): {output.squeeze()}")
    
    # Convert to probabilities
    probs = torch.sigmoid(output)
    print(f"Probabilities: {probs.squeeze()}")
    
    print("\n✓ Forward pass successful!")


def demo_dataset():
    """Demonstrate dataset creation and loading"""
    print("\n" + "="*60)
    print("Demo 2: Dataset and DataLoader")
    print("="*60)
    
    # Generate synthetic data
    print("\nGenerating synthetic data...")
    ts_data, img_feats, text_feats, targets = generate_synthetic_data(
        n_samples=1000,
        n_ts_features=10
    )
    
    print(f"\nData shapes:")
    print(f"  Time series: {ts_data.shape}")
    print(f"  Image features: {img_feats.shape}")
    print(f"  Text features: {text_feats.shape}")
    print(f"  Targets: {targets.shape}")
    
    # Create dataset
    dataset = FinancialMultimodalDataset(
        ts_data=ts_data,
        img_features=img_feats,
        text_features=text_feats,
        targets=targets,
        lookback_window=40,
        forecast_horizon=7
    )
    
    print(f"\nDataset size: {len(dataset)} samples")
    
    # Create dataloader
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    # Get one batch
    batch = next(iter(dataloader))
    
    print(f"\nBatch contents:")
    for key, val in batch.items():
        print(f"  {key}: {val.shape}")
    
    print("\n✓ Dataset creation successful!")


def demo_training_step():
    """Demonstrate a single training step"""
    print("\n" + "="*60)
    print("Demo 3: Single Training Step")
    print("="*60)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    model = FusionITT(
        ts_input_dim=10,
        img_input_dim=768,
        text_input_dim=4096,
        hidden_dim=128,
        n_tokens=8,
        patch_size=5
    ).to(device)
    
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    # Generate batch
    ts_data, img_feats, text_feats, targets = generate_synthetic_data(n_samples=100)
    dataset = FinancialMultimodalDataset(
        ts_data=ts_data,
        img_features=img_feats,
        text_features=text_feats,
        targets=targets,
        lookback_window=40,
        forecast_horizon=7
    )
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    # Training step
    model.train()
    batch = next(iter(dataloader))
    
    x_ts = batch['ts'].to(device)
    x_img = batch['img'].unsqueeze(1).expand(-1, 49, -1).to(device)
    x_text = batch['text'].unsqueeze(1).expand(-1, 256, -1).to(device)
    target = batch['target'].to(device)
    
    print(f"\nBatch moved to {device}")
    print(f"  x_ts: {x_ts.shape}")
    print(f"  x_img: {x_img.shape}")
    print(f"  x_text: {x_text.shape}")
    print(f"  target: {target.shape}")
    
    # Forward pass
    optimizer.zero_grad()
    output = model(x_ts, x_img, x_text)
    loss = criterion(output, target)
    
    print(f"\nLoss: {loss.item():.4f}")
    
    # Backward pass
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    
    print("\n✓ Training step successful!")


def demo_component_shapes():
    """Show intermediate shapes in model components"""
    print("\n" + "="*60)
    print("Demo 4: Component-wise Shape Tracking")
    print("="*60)
    
    from fusionitt_model import (
        PatchTokenizer,
        TokenCompressor,
        ModalityAdapter,
        HyperRepresentationAlignmentModule,
        ExpertFusionTransformer
    )
    
    batch_size = 2
    hidden_dim = 128
    n_tokens = 8
    
    print("\n1. Patch Tokenizer:")
    patch_tokenizer = PatchTokenizer(input_dim=10, patch_size=5, hidden_dim=hidden_dim)
    x_ts = torch.randn(batch_size, 40, 10)
    patches = patch_tokenizer(x_ts)
    print(f"   Input: {x_ts.shape} -> Output: {patches.shape}")
    
    print("\n2. Token Compressor:")
    compressor = TokenCompressor(n_tokens=n_tokens, hidden_dim=hidden_dim)
    compressed = compressor(patches)
    print(f"   Input: {patches.shape} -> Output: {compressed.shape}")
    
    print("\n3. Modality Adapter:")
    adapter = ModalityAdapter(hidden_dim=hidden_dim)
    adapted = adapter(compressed)
    print(f"   Input: {compressed.shape} -> Output: {adapted.shape}")
    
    print("\n4. HRAM:")
    hram = HyperRepresentationAlignmentModule(hidden_dim=hidden_dim)
    h_ts = torch.randn(batch_size, n_tokens, hidden_dim)
    h_text = torch.randn(batch_size, n_tokens, hidden_dim)
    h_img = torch.randn(batch_size, n_tokens, hidden_dim)
    h_ts_high, h_hyper = hram(h_ts, h_text, h_img)
    print(f"   Inputs: {h_ts.shape}, {h_text.shape}, {h_img.shape}")
    print(f"   Outputs: {h_ts_high.shape}, {h_hyper.shape}")
    
    print("\n5. Expert Fusion Transformer:")
    eft = ExpertFusionTransformer(hidden_dim=hidden_dim)
    h_ts_with_agg = torch.randn(batch_size, n_tokens + 1, hidden_dim)
    h_hyper_with_agg = torch.randn(batch_size, n_tokens + 1, hidden_dim)
    fused = eft(h_ts_with_agg, h_hyper_with_agg)
    print(f"   Inputs: {h_ts_with_agg.shape}, {h_hyper_with_agg.shape}")
    print(f"   Output: {fused.shape}")
    
    print("\n✓ All components working correctly!")


def main():
    """Run all demos"""
    print("\n" + "="*60)
    print("FusionITT Model Demo")
    print("="*60)
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run demos
    demo_model_forward()
    demo_dataset()
    demo_training_step()
    demo_component_shapes()
    
    print("\n" + "="*60)
    print("All demos completed successfully! ✓")
    print("="*60)
    print("\nNext steps:")
    print("  1. Run 'python train.py' for full training")
    print("  2. Check 'python evaluate.py' for evaluation")
    print("  3. Read README.md for detailed documentation")
    print()


if __name__ == "__main__":
    main()
