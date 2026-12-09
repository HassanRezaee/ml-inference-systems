"""Compact decoder from the companion post-training lab, with incremental inference."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    context: int = 80
    width: int = 64
    layers: int = 2
    heads: int = 4
    dropout: float = .0

    def __post_init__(self):
        if (min(self.width, self.heads, self.layers) < 1 or self.width % self.heads
                or self.context < 8 or self.vocab_size < 16 or not 0 <= self.dropout < 1):
            raise ValueError("Invalid Transformer dimensions")


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.heads = cfg.heads
        self.qkv = nn.Linear(cfg.width, 3*cfg.width, bias=False)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (z.reshape(b, t, self.heads, c//self.heads).transpose(1, 2) for z in (q,k,v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                             dropout_p=self.dropout if self.training else 0.)
        return self.out(y.transpose(1,2).contiguous().reshape(b,t,c))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.width)
        self.attn = Attention(cfg)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.mlp = nn.Sequential(nn.Linear(cfg.width, cfg.width*4, bias=False),
                                 nn.GELU(), nn.Linear(cfg.width*4, cfg.width, bias=False),
                                 nn.Dropout(cfg.dropout))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class Decoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.config = cfg
        self.token = nn.Embedding(cfg.vocab_size, cfg.width)
        self.position = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, cfg.vocab_size, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def hidden(self, tokens):
        if tokens.shape[1] > self.config.context:
            raise ValueError("Sequence exceeds context")
        x = self.token(tokens) + self.position(torch.arange(tokens.shape[1], device=tokens.device))
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, tokens, positions=None):
        x = self.hidden(tokens)
        if positions is not None:
            x = x.gather(1, positions.unsqueeze(-1).expand(-1,-1,x.shape[-1]))
        return self.head(x)

    def next_logits(self, tokens):
        return self.head(self.hidden(tokens)[:, -1])

    def step(self, tokens, cache=None):
        """Prefill an unpadded sequence, or append exactly one token to a KV cache.

        The cache belongs to one equal-length batch, never shared between requests.
        Positions are absolute. A single incremental query can see every cached key.
        """
        if tokens.ndim != 2 or tokens.shape[1] < 1:
            raise ValueError("Expected nonempty [batch, time] token tensor")
        if cache is not None and (len(cache) != len(self.blocks) or tokens.shape[1] != 1):
            raise ValueError("Incremental decoding requires one token per sequence")
        offset = 0 if cache is None else cache[0][0].shape[-2]
        if offset + tokens.shape[1] > self.config.context:
            raise ValueError("Sequence exceeds context")
        x = self.token(tokens) + self.position(torch.arange(offset, offset + tokens.shape[1], device=tokens.device))
        updated = []
        for i, block in enumerate(self.blocks):
            a = block.attn
            z = block.norm1(x)
            b, t, c = z.shape
            q, k, v = a.qkv(z).chunk(3, dim=-1)
            q, k, v = (p.reshape(b, t, a.heads, c // a.heads).transpose(1, 2) for p in (q,k,v))
            if cache is not None:
                old_k, old_v = cache[i]
                k, v = torch.cat((old_k,k), dim=-2), torch.cat((old_v,v), dim=-2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None, dropout_p=0.)
            x = x + a.out(y.transpose(1,2).contiguous().reshape(b,t,c))
            x = x + block.mlp(block.norm2(x))
            updated.append((k,v))
        return self.head(self.norm(x)[:, -1]), updated


def load_decoder(path):
    """Only accept the supplied dense tensor checkpoint; no pickle object loading."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["rank"] != 0:
        raise ValueError("Expected a dense checkpoint")
    model = Decoder(ModelConfig(**payload["config"]))
    model.load_state_dict(payload["state"], strict=True)
    return model.eval().requires_grad_(False)
