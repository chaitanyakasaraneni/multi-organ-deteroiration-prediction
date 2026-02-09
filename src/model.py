"""
Multi-Organ Deterioration Prediction Model
Implements Bidirectional LSTM with Multi-Head Attention for temporal clinical data
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism for temporal features"""
    
    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [batch_size, seq_len, hidden_dim]
            mask: [batch_size, seq_len] optional padding mask
        Returns:
            output: [batch_size, seq_len, hidden_dim]
            attention_weights: [batch_size, num_heads, seq_len, seq_len]
        """
        batch_size, seq_len, _ = x.shape
        
        # Linear projections and reshape for multi-head attention
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))
        
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, float('-inf'))
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        
        # Reshape and project
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)
        output = self.out_proj(context)
        
        return output, attention_weights


class MultiOrganLSTM(nn.Module):
    """
    Bidirectional LSTM with Attention for Multi-Organ Deterioration Prediction
    
    Architecture:
    1. Input embedding layer
    2. Bidirectional LSTM layers
    3. Multi-head attention mechanism
    4. Organ-specific prediction heads
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 3,
        num_organs: int = 5,
        dropout: float = 0.3,
        bidirectional: bool = True,
        use_attention: bool = True,
        attention_heads: int = 4
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_organs = num_organs
        self.bidirectional = bidirectional
        self.use_attention = use_attention
        
        # Input embedding
        self.input_embedding = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Attention mechanism
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        if use_attention:
            self.attention = MultiHeadAttention(
                hidden_dim=lstm_output_dim,
                num_heads=attention_heads,
                dropout=dropout
            )
            self.attention_norm = nn.LayerNorm(lstm_output_dim)
        
        # Organ-specific prediction heads
        self.organ_classifiers = nn.ModuleDict({
            'cardiovascular': self._build_classifier(lstm_output_dim, dropout),
            'respiratory': self._build_classifier(lstm_output_dim, dropout),
            'renal': self._build_classifier(lstm_output_dim, dropout),
            'hepatic': self._build_classifier(lstm_output_dim, dropout),
            'neurological': self._build_classifier(lstm_output_dim, dropout)
        })
        
        # Global pooling layer
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
    def _build_classifier(self, input_dim: int, dropout: float) -> nn.Module:
        """Build organ-specific classifier head"""
        return nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.LayerNorm(input_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim // 2, input_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim // 4, 1),
            nn.Sigmoid()
        )
    
    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None
    ) -> Tuple[dict, Optional[torch.Tensor]]:
        """
        Forward pass
        
        Args:
            x: [batch_size, seq_len, input_dim] - temporal clinical features
            lengths: [batch_size] - actual sequence lengths (for padding)
            
        Returns:
            predictions: dict of organ-specific predictions
            attention_weights: attention weights if use_attention=True
        """
        batch_size, seq_len, _ = x.shape
        
        # Input embedding
        x = self.input_embedding(x)  # [batch_size, seq_len, hidden_dim]
        
        # LSTM
        if lengths is not None:
            # Pack padded sequences for efficiency
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
        
        lstm_out, (hidden, cell) = self.lstm(x)
        
        if lengths is not None:
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
        
        # Attention mechanism
        attention_weights = None
        if self.use_attention:
            attended_out, attention_weights = self.attention(lstm_out)
            lstm_out = self.attention_norm(lstm_out + attended_out)  # Residual connection
        
        # Global pooling across time dimension
        # [batch_size, hidden_dim, seq_len] -> [batch_size, hidden_dim, 1]
        pooled = self.global_pool(lstm_out.transpose(1, 2)).squeeze(-1)
        
        # Organ-specific predictions
        predictions = {}
        for organ_name, classifier in self.organ_classifiers.items():
            predictions[organ_name] = classifier(pooled).squeeze(-1)
        
        return predictions, attention_weights
    
    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Extract attention weights for interpretability"""
        with torch.no_grad():
            _, attention_weights = self.forward(x)
        return attention_weights


class MultiOrganTransformer(nn.Module):
    """
    Alternative architecture using Transformer encoder
    Can be used for ablation studies
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 6,
        num_heads: int = 8,
        num_organs: int = 5,
        dropout: float = 0.3,
        max_seq_len: int = 48
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Input embedding with positional encoding
        self.input_embedding = nn.Linear(input_dim, hidden_dim)
        self.pos_encoding = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_organs),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, input_dim]
            mask: [batch_size, seq_len] padding mask
        Returns:
            predictions: [batch_size, num_organs]
        """
        batch_size, seq_len, _ = x.shape
        
        # Embedding + positional encoding
        x = self.input_embedding(x)
        x = x + self.pos_encoding[:, :seq_len, :]
        
        # Transformer encoding
        if mask is not None:
            mask = ~mask.bool()  # Transformer expects True for padding
        x = self.transformer(x, src_key_padding_mask=mask)
        
        # Pool and classify
        x = x.mean(dim=1)  # Global average pooling
        predictions = self.classifier(x)
        
        return predictions


def get_model(config: dict) -> nn.Module:
    """Factory function to create model based on configuration"""
    model_name = config.get('name', 'MultiOrganLSTM')
    
    if model_name == 'MultiOrganLSTM':
        return MultiOrganLSTM(
            input_dim=config['input_dim'],
            hidden_dim=config.get('hidden_dim', 256),
            num_layers=config.get('num_layers', 3),
            dropout=config.get('dropout', 0.3),
            bidirectional=config.get('bidirectional', True),
            use_attention=config.get('attention', True),
            attention_heads=config.get('attention_heads', 4)
        )
    elif model_name == 'MultiOrganTransformer':
        return MultiOrganTransformer(
            input_dim=config['input_dim'],
            hidden_dim=config.get('hidden_dim', 256),
            num_layers=config.get('num_layers', 6),
            num_heads=config.get('attention_heads', 8),
            dropout=config.get('dropout', 0.3)
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


if __name__ == "__main__":
    # Test model
    batch_size = 32
    seq_len = 24
    input_dim = 50
    
    model = MultiOrganLSTM(input_dim=input_dim)
    x = torch.randn(batch_size, seq_len, input_dim)
    
    predictions, attention = model(x)
    
    print("Model output shapes:")
    for organ, pred in predictions.items():
        print(f"  {organ}: {pred.shape}")
    if attention is not None:
        print(f"  Attention weights: {attention.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")
