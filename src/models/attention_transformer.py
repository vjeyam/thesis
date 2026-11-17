import torch
import torch.nn as nn

class AttentionTransformer(nn.Module):
    def __init__(
        self,
        input_size,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.2,
        num_classes=3,
        max_seq_len=128,
    ):
        super().__init__()
        
        self.input_projection = nn.Linear(input_size, d_model)
        
        # Learned temporal position embeddings
        self.position_embedding = nn.Embedding(
            max_seq_len, d_model
        )
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        
        self.layer_norm = nn.LayerNorm(d_model)
        
        # Attention pooling over the historical days
        self.attention_pool = nn.Linear(d_model, 1)
        
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        
    def forward(self, x):
        # x: [batch, sequence_length, input_size]
        batch_size, seq_len, _ = x.shape
        
        if seq_len > self.position_embedding.num_embeddings:
            raise ValueError("Sequence exceeds max_seq_len")
        
        positions = torch.arange(
            seq_len, device=x.device
        )
        
        x = self.input_projection(x)
        x = x + self.position_embedding(positions)[None, :, :]
        
        # All historical observations in the window are available at the prediction cutoff
        encoded = self.encoder(x)
        encoded = self.layer_norm(encoded)
        
        # Learn the relative importance of each day
        attention_scores = self.attention_pool(
            encoded
        ).squeeze(-1)
        
        attention_weights = torch.softmax(
            attention_scores, dim=1
        )
        
        context = torch.sum(
            encoded * attention_weights.unsqueeze(-1),
            dim=1,
        )
        
        logits = self.classifier(context)
        
        return logits