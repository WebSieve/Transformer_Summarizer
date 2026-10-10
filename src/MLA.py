import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
import numpy as np
import warnings

warnings.filterwarnings("ignore")


@dataclass
class MLEConfig:
    embed_dim: int
    num_heads: int
    kv_lora_rank: int
    qk_rope_dim: int
    qk_nope_dim: int
    v_head_dim: int
    attention_dropout: float = 0.1


class MultiHeadLatentAttention(nn.Module):
    def __init__(self, config: MLEConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.embed_dim
        self.num_heads = config.num_heads
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_rope_dim = config.qk_rope_dim
        self.qk_nope_dim = config.qk_nope_dim
        self.v_head_dim = config.v_head_dim
        self.q_head_dim = self.qk_rope_dim + self.qk_nope_dim

        self.kv_down = nn.Linear(
            config.embed_dim, (config.kv_lora_rank + config.qk_rope_dim), bias=False
        )

        self.kv_up = nn.Linear(
            config.kv_lora_rank,
            config.num_heads * (self.v_head_dim + self.qk_nope_dim),
            bias=False,
        )

        self.q_proj = nn.Linear(
            config.embed_dim, config.num_heads * self.q_head_dim, bias=False
        )

        self.out_proj = nn.Linear(
            config.num_heads * self.v_head_dim, config.embed_dim, bias=False
        )

        self.scale = self.q_head_dim**-0.5
        self.attn_drop = nn.Dropout(config.attention_dropout)

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
