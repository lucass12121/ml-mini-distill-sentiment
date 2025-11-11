import torch
import torch.nn as nn


class BiLSTMClassifier(nn.Module):
    """
    轻量学生模型（双向 LSTM）+ mask-aware pooling
    - vocab_size: 由 teacher 的 tokenizer.vocab_size 决定
    - embed_dim/hidden_size 可根据机器性能调小/调大
    """
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_size: int = 128,
        num_layers: int = 1,
        num_classes: int = 2,
        pad_idx: int = 0,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, input_ids, attention_mask=None):
        # input_ids: [B, T], attention_mask: [B, T]
        x = self.embedding(input_ids)          # [B, T, E]
        x, _ = self.lstm(x)                    # [B, T, 2H]

        if attention_mask is None:
            pooled = x.mean(dim=1)             # 兜底：不带 mask 的均值
        else:
            # 仅对有效 token 做加权均值，避免 padding 影响
            mask = attention_mask.unsqueeze(-1).float()  # [B, T, 1]
            x = x * mask
            lengths = mask.sum(dim=1).clamp(min=1.0)     # [B, 1]
            pooled = x.sum(dim=1) / lengths              # [B, 2H]

        pooled = self.dropout(pooled)
        return self.fc(pooled)
