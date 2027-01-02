import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

# Hyper parameters
head_size = 16
batch_size = 4
n_embed = 32
context_length = 8
lr = 1e-3
epochs = 5000
dropout = 0.2

class AttentionHead(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.W_k = nn.Linear(n_embed, head_size, bias=False)
        self.W_q = nn.Linear(n_embed, head_size, bias=False)
        self.W_v = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(size=(context_length, context_length))))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.W_k(x)
        q = self.W_q(x)
        v = self.W_v(x)

        wei = q @ k.transpose(-2,-1) * head_size**(-0.5)
        wei = wei.masked_fill(self.tril[:T,:T] == 0,float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        out = wei @ v
        return out

class MultiheadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([AttentionHead(head_size) for _ in range(num_heads)])
        self.ff = nn.Linear(num_heads * head_size, n_embed) # Projection layer to facilitate skip connections

    def forward(self, x):
        out = [h(x) for h in self.heads]
        out = torch.cat(out, dim=-1)
        out = self.ff(out)
        return out

class FeedForward(nn.Module):
    def __init__(self, n_embed):
        super().__init__()
        self.ff = nn.Sequential(nn.Linear(n_embed, 4* n_embed),
                                nn.ReLU(), 
                                nn.Linear(4*n_embed,n_embed),
                                nn.Dropout(dropout))
    def forward(self, x):
        return self.ff(x)

class AttentionBlock(nn.Module):
    def __init__(self, n_heads, n_embed):
        super().__init__()
        self.multihead_attention = MultiheadAttention(n_heads, n_embed//n_heads)
        self.ff = FeedForward(n_embed)
        self.layernorm1 = LayerNorm(n_embed)
        self.layernorm2 = LayerNorm(n_embed)

    def forward(self, x):
        out = self.multihead_attention(self.layernorm1(x))
        res = out + x
        out = self.ff(self.layernorm2(res))
        out = out + res
        return out

class LayerNorm(nn.Module):
    def __init__(self, dim, eps = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self,x:torch.Tensor):
        mean = x.mean(dim = -1, keepdim=True)
        var = x.var(dim = -1, keepdim=True, unbiased=False)
        out = ((x - mean)/torch.sqrt(var + self.eps))
        out = out * self.gamma + self.beta
        return out
