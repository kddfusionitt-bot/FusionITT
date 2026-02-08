"""
FusionITT: Dominance-Aware Multimodal Model for Financial Time-Series Forecasting
Main model implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import math


class PatchTokenizer(nn.Module):
    """Time-series patch tokenization module"""
    def __init__(self, input_dim: int, patch_size: int, hidden_dim: int):
        super().__init__()
        self.patch_size = patch_size
        self.projection = nn.Linear(patch_size * input_dim, hidden_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, features]
        batch_size, seq_len, n_features = x.shape
        n_patches = seq_len // self.patch_size
        
        # Reshape into patches
        x = x[:, :n_patches * self.patch_size, :]
        x = x.reshape(batch_size, n_patches, self.patch_size, n_features)
        x = x.reshape(batch_size, n_patches, -1)  # Flatten patches
        
        # Project to hidden dimension
        x = self.projection(x)
        return x


class TimeSeriesEncoder(nn.Module):
    """Lightweight time-series encoder"""
    def __init__(self, hidden_dim: int, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.pos_encoding = PositionalEncoding(hidden_dim, dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pos_encoding(x)
        return self.encoder(x)


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TokenCompressor(nn.Module):
    """Learnable token compressor with cross-attention"""
    def __init__(self, n_tokens: int, hidden_dim: int, n_heads: int = 4):
        super().__init__()
        self.query_tokens = nn.Parameter(torch.randn(1, n_tokens, hidden_dim))
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=n_heads,
            batch_first=True
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        queries = self.query_tokens.expand(batch_size, -1, -1)
        
        # Cross-attention: queries attend to input tokens
        compressed, _ = self.cross_attention(queries, x, x)
        compressed = self.layer_norm(compressed)
        return compressed


class ModalityAdapter(nn.Module):
    """Lightweight modality-specific Transformer adapter"""
    def __init__(self, hidden_dim: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)
        
        # Feedforward
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x


class HyperRepresentationAlignmentModule(nn.Module):
    """HRAM: Multi-scale TS-guided cross-modal alignment"""
    def __init__(self, hidden_dim: int, n_heads: int = 8, n_alignment_layers: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_alignment_layers = n_alignment_layers
        
        # Multi-scale TS encoders (2 additional layers for middle and high-level)
        self.ts_encoders = nn.ModuleList([
            self._make_ts_layer(hidden_dim, n_heads) for _ in range(2)
        ])
        
        # Cross-modal attention projections for each alignment layer
        self.text_projections = nn.ModuleList([
            nn.ModuleDict({
                'q': nn.Linear(hidden_dim, hidden_dim),
                'k': nn.Linear(hidden_dim, hidden_dim),
                'v': nn.Linear(hidden_dim, hidden_dim),
            }) for _ in range(n_alignment_layers)
        ])
        
        self.img_projections = nn.ModuleList([
            nn.ModuleDict({
                'q': nn.Linear(hidden_dim, hidden_dim),
                'k': nn.Linear(hidden_dim, hidden_dim),
                'v': nn.Linear(hidden_dim, hidden_dim),
            }) for _ in range(n_alignment_layers)
        ])
        
        # TS-Gates
        self.text_gates = nn.ModuleList([
            nn.Linear(hidden_dim, 1) for _ in range(n_alignment_layers)
        ])
        self.img_gates = nn.ModuleList([
            nn.Linear(hidden_dim, 1) for _ in range(n_alignment_layers)
        ])
        
        self.n_heads = n_heads
        
    def _make_ts_layer(self, hidden_dim: int, n_heads: int) -> nn.Module:
        return nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True
        )
    
    def forward(self, h_ts: torch.Tensor, h_text: torch.Tensor, 
                h_img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            h_ts: [batch, T, hidden_dim] - low-level TS features
            h_text: [batch, T, hidden_dim] - text features
            h_img: [batch, T, hidden_dim] - image features
        Returns:
            h_ts_final: high-level TS features
            h_hyper: aligned hyper-representation
        """
        batch_size, T, hidden_dim = h_ts.shape
        
        # Build multi-scale TS representations
        ts_scales = [h_ts]  # Level 1 (low-level)
        for encoder in self.ts_encoders:
            ts_scales.append(encoder(ts_scales[-1]))  # Levels 2, 3
        
        # Initialize hyper-representation
        h_hyper = torch.zeros_like(h_ts)
        
        # Iterative alignment across layers
        for layer_idx in range(self.n_alignment_layers):
            # Use corresponding or high-level TS features as anchor
            ts_anchor = ts_scales[min(layer_idx + 1, len(ts_scales) - 1)]
            
            # TS-Text attention
            Q_ts = self.text_projections[layer_idx]['q'](ts_anchor)
            K_text = self.text_projections[layer_idx]['k'](h_text)
            V_text = self.text_projections[layer_idx]['v'](h_text)
            
            alpha = self._scaled_dot_product_attention(Q_ts, K_text, V_text)
            
            # TS-Image attention
            K_img = self.img_projections[layer_idx]['k'](h_img)
            V_img = self.img_projections[layer_idx]['v'](h_img)
            
            beta = self._scaled_dot_product_attention(Q_ts, K_img, V_img)
            
            # TS-guided gating
            ts_pooled = ts_anchor.mean(dim=1)  # [batch, hidden_dim]
            r_text = torch.sigmoid(self.text_gates[layer_idx](ts_pooled))  # [batch, 1]
            r_img = torch.sigmoid(self.img_gates[layer_idx](ts_pooled))
            
            # Update hyper-representation
            h_hyper = h_hyper + r_text.unsqueeze(1) * alpha + r_img.unsqueeze(1) * beta
        
        return ts_scales[-1], h_hyper  # Return high-level TS and final hyper-rep
    
    def _scaled_dot_product_attention(self, Q: torch.Tensor, K: torch.Tensor, 
                                     V: torch.Tensor) -> torch.Tensor:
        """Compute scaled dot-product attention"""
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
        attn_weights = F.softmax(scores, dim=-1)
        return torch.matmul(attn_weights, V)


class ExpertFusionTransformer(nn.Module):
    """Expert Fusion Transformer with modality-specific experts and routing"""
    def __init__(self, hidden_dim: int, n_layers: int = 2, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_layers = n_layers
        
        # Modality-specific layer norms
        self.ts_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(n_layers)
        ])
        self.hyper_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(n_layers)
        ])
        
        # Cross-attention projections (TS queries, hyper keys/values)
        self.cross_attn_q = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers)
        ])
        self.cross_attn_k = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers)
        ])
        self.cross_attn_v = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers)
        ])
        
        # Routing gates
        self.routing_gates = nn.ModuleList([
            nn.Linear(hidden_dim, 1) for _ in range(n_layers)
        ])
        
        # Modality-specific FFNs
        self.ts_ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 4, hidden_dim),
                nn.Dropout(dropout)
            ) for _ in range(n_layers)
        ])
        
        self.hyper_ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 4, hidden_dim),
                nn.Dropout(dropout)
            ) for _ in range(n_layers)
        ])
        
        self.ts_ffn_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(n_layers)
        ])
        self.hyper_ffn_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(n_layers)
        ])
        
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        
    def forward(self, h_ts: torch.Tensor, h_hyper: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h_ts: [batch, T+1, hidden_dim] - TS tokens with aggregation token
            h_hyper: [batch, T+1, hidden_dim] - hyper tokens with aggregation token
        Returns:
            fused representation from aggregation token
        """
        for layer_idx in range(self.n_layers):
            # TS-to-hyper cross-attention
            Q = self.cross_attn_q[layer_idx](self.ts_norms[layer_idx](h_ts))
            K = self.cross_attn_k[layer_idx](self.hyper_norms[layer_idx](h_hyper))
            V = self.cross_attn_v[layer_idx](self.hyper_norms[layer_idx](h_hyper))
            
            # Compute attention
            delta_h = self._cross_attention(Q, K, V)
            
            # Routing gate
            ts_pooled = h_ts.mean(dim=1)
            rho = torch.sigmoid(self.routing_gates[layer_idx](ts_pooled))
            
            # Inject hyper information with gating
            h_ts_updated = h_ts + rho.unsqueeze(1).unsqueeze(2) * delta_h
            
            # TS-expert FFN
            h_ts = h_ts_updated + self.ts_ffns[layer_idx](
                self.ts_ffn_norms[layer_idx](h_ts_updated)
            )
            
            # Hyper-expert FFN (optional self-update)
            h_hyper = h_hyper + self.hyper_ffns[layer_idx](
                self.hyper_ffn_norms[layer_idx](h_hyper)
            )
        
        # Return aggregation token from TS stream
        return h_ts[:, 0, :]  # [batch, hidden_dim]
    
    def _cross_attention(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """Multi-head cross-attention"""
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
        attn_weights = F.softmax(scores, dim=-1)
        return torch.matmul(attn_weights, V)


class FusionITT(nn.Module):
    """
    FusionITT: Dominance-Aware Multimodal Model for Financial Time-Series Forecasting
    """
    def __init__(
        self,
        ts_input_dim: int = 10,
        img_input_dim: int = 768,  # ViT output dim
        text_input_dim: int = 4096,  # LLM output dim
        hidden_dim: int = 128,
        n_tokens: int = 8,
        patch_size: int = 5,
        lookback_window: int = 40,
        n_alignment_layers: int = 3,
        n_fusion_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
        output_dim: int = 1
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.n_tokens = n_tokens
        
        # ===== Time-Series Pathway =====
        self.ts_patch_tokenizer = PatchTokenizer(ts_input_dim, patch_size, hidden_dim)
        self.ts_encoder = TimeSeriesEncoder(hidden_dim, n_heads, n_layers=2, dropout=dropout)
        self.ts_compressor = TokenCompressor(n_tokens, hidden_dim, n_heads)
        self.ts_adapter = ModalityAdapter(hidden_dim, n_heads, dropout)
        
        # ===== Image Pathway =====
        # Note: Assumes ViT features are provided as input (frozen ViT is external)
        self.img_projection = nn.Linear(img_input_dim, hidden_dim)
        self.img_compressor = TokenCompressor(n_tokens, hidden_dim, n_heads)
        self.img_adapter = ModalityAdapter(hidden_dim, n_heads, dropout)
        
        # ===== Text Pathway =====
        # Note: Assumes LLM features are provided as input (frozen LLM + LoRA is external)
        self.text_projection = nn.Linear(text_input_dim, hidden_dim)
        self.text_compressor = TokenCompressor(n_tokens, hidden_dim, n_heads)
        self.text_adapter = ModalityAdapter(hidden_dim, n_heads, dropout)
        
        # ===== Hyper-Representation Alignment Module =====
        self.hram = HyperRepresentationAlignmentModule(
            hidden_dim, n_heads=8, n_alignment_layers=n_alignment_layers
        )
        
        # ===== Expert Fusion Transformer =====
        self.eft = ExpertFusionTransformer(
            hidden_dim, n_layers=n_fusion_layers, n_heads=n_heads, dropout=dropout
        )
        
        # ===== Aggregation Token =====
        self.agg_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
        # ===== Prediction Head =====
        self.prediction_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(
        self, 
        x_ts: torch.Tensor,
        x_img: torch.Tensor,
        x_text: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x_ts: [batch, seq_len, ts_features] - numerical time series
            x_img: [batch, img_seq_len, img_features] - ViT features from charts
            x_text: [batch, text_seq_len, text_features] - LLM features from news
        Returns:
            predictions: [batch, output_dim]
        """
        batch_size = x_ts.size(0)
        
        # ===== 1. Modality Feature Extraction =====
        # Time series
        h_ts = self.ts_patch_tokenizer(x_ts)
        h_ts = self.ts_encoder(h_ts)
        h_ts = self.ts_compressor(h_ts)
        h_ts = self.ts_adapter(h_ts)  # [batch, n_tokens, hidden_dim]
        
        # Image
        h_img = self.img_projection(x_img)
        h_img = self.img_compressor(h_img)
        h_img = self.img_adapter(h_img)  # [batch, n_tokens, hidden_dim]
        
        # Text
        h_text = self.text_projection(x_text)
        h_text = self.text_compressor(h_text)
        h_text = self.text_adapter(h_text)  # [batch, n_tokens, hidden_dim]
        
        # ===== 2. Hyper-Representation Alignment =====
        h_ts_high, h_hyper = self.hram(h_ts, h_text, h_img)
        # h_ts_high: [batch, n_tokens, hidden_dim] - high-level TS
        # h_hyper: [batch, n_tokens, hidden_dim] - aligned hyper-representation
        
        # ===== 3. Concatenate with Aggregation Token =====
        agg_token = self.agg_token.expand(batch_size, -1, -1)
        h_ts_with_agg = torch.cat([agg_token, h_ts_high], dim=1)
        h_hyper_with_agg = torch.cat([agg_token, h_hyper], dim=1)
        
        # ===== 4. Expert Fusion Transformer =====
        fused_repr = self.eft(h_ts_with_agg, h_hyper_with_agg)
        # fused_repr: [batch, hidden_dim]
        
        # ===== 5. Prediction =====
        output = self.prediction_head(fused_repr)
        return output


# Simplified version without HRAM or EFT for ablation studies
class FusionITT_NoHRAM(FusionITT):
    """FusionITT without HRAM - for ablation"""
    def forward(self, x_ts, x_img, x_text):
        batch_size = x_ts.size(0)
        
        # Feature extraction (same as base)
        h_ts = self.ts_patch_tokenizer(x_ts)
        h_ts = self.ts_encoder(h_ts)
        h_ts = self.ts_compressor(h_ts)
        h_ts = self.ts_adapter(h_ts)
        
        # Skip HRAM - use simple concatenation
        h_img = self.img_projection(x_img)
        h_img = self.img_compressor(h_img)
        h_text = self.text_projection(x_text)
        h_text = self.text_compressor(h_text)
        
        # Simple fusion
        h_fused = torch.cat([h_ts, h_img, h_text], dim=1)
        h_fused = h_fused.mean(dim=1)
        
        output = self.prediction_head(h_fused)
        return output


if __name__ == "__main__":
    # Test the model
    batch_size = 4
    seq_len = 40
    ts_features = 10
    
    model = FusionITT(
        ts_input_dim=ts_features,
        img_input_dim=768,
        text_input_dim=4096,
        hidden_dim=128,
        n_tokens=8,
        patch_size=5
    )
    
    # Dummy inputs
    x_ts = torch.randn(batch_size, seq_len, ts_features)
    x_img = torch.randn(batch_size, 49, 768)  # ViT patches
    x_text = torch.randn(batch_size, 256, 4096)  # LLM tokens
    
    output = model(x_ts, x_img, x_text)
    print(f"Output shape: {output.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
