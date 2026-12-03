"""Encode market history before fusing it with aligned daily news features."""
import torch
from torch import nn

from src.models.attention import AttentionTransformer


class MarketNewsTransformer(AttentionTransformer):
    def __init__(self, market_size, news_size, d_model=64, dropout=0.2):
        super().__init__(market_size, d_model=d_model, dropout=dropout)
        self.news_projection = None
        if news_size > 0:
            self.news_projection = nn.Sequential(
                nn.Linear(news_size, d_model),
                nn.GELU(),
                nn.LayerNorm(d_model),
            )
            self.news_gate = nn.Linear(2 * d_model, d_model)
        self.fusion_norm = nn.LayerNorm(d_model)

    def forward(self, market, news):
        seq_len = market.size(1)
        if seq_len > self.position_embedding.num_embeddings:
            raise ValueError("Sequence exceeds max_seq_len")
        positions = torch.arange(seq_len, device=market.device)
        market = self.input_projection(market) + self.position_embedding(positions)
        market = self.layer_norm(self.encoder(market))
        if self.news_projection is not None:
            news = self.news_projection(news)
            gate = torch.sigmoid(self.news_gate(torch.cat((market, news), dim=-1)))
            market = market + gate * news
        fused = self.fusion_norm(market)
        weights = self.attention_pool(fused).softmax(dim=1)
        return self.classifier((fused * weights).sum(dim=1))


class PackedMarketNewsTransformer(MarketNewsTransformer):
    """Split the existing batched tensor at the market feature boundary."""

    def __init__(self, market_size, news_size):
        super().__init__(market_size, news_size)
        self.market_size = market_size

    def forward(self, inputs):
        return super().forward(inputs[..., :self.market_size], inputs[..., self.market_size:])
