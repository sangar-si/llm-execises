import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
torch.manual_seed(1337)

# Hyper parameters
head_size = 16
batch_size = 4
n_embed = 32
block_size = 8
lr = 1e-3
epochs = 5000
dropout = 0.2

# Data operations
with open('/home/mylab/Studies/LLM/input.txt','r', encoding="utf-8") as f:
    corpus = f.read()


chars = set(corpus)
stoi = {c:i for i,c in enumerate(chars)}
itos = {i:c for i,c in enumerate(chars)}

vocab_size = len(chars)


def encode(token):
    return [stoi[c] for c in token] 

def decode(token):
    return "".join([itos[c] for c in token])

enc_corpus = encode(corpus)

split_idx = int(0.9 * len(enc_corpus))
train_set = torch.tensor(enc_corpus[:split_idx])
val_set = torch.tensor(enc_corpus[split_idx:])

def get_data(data, block_size = 8, batch = 4):
    idxs = torch.randint(low=0, high = len(data)-block_size, size = (batch,))
    x = torch.stack([data[idx:idx+block_size] for idx in idxs])
    y = torch.stack([data[idx+1:idx+block_size+1] for idx in idxs])
    return x,y
    
x,y = get_data(train_set)

class MLP(nn.Module):
    def __init__(self, n_embed):
        super().__init__()
        self.ff = nn.Sequential(nn.Linear(n_embed, 4* n_embed),
                                nn.ReLU(), 
                                nn.Linear(4*n_embed,n_embed))
    def forward(self, x):
        return self.ff(x)

class LayerNorm():
    pass
        

class MultiheadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([AttentionHead(head_size) for _ in range(num_heads)])
        self.linear = nn.Linear(n_embed, n_embed) # Projection layer to facilitate skip connections

    def forward(self, x):
        out = [h(x) for h in self.heads]
        out = torch.cat(out, dim=-1)
        out = self.linear(out)
        return out

# Model definition
class AttentionHead(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.head_size = head_size
        self.key = nn.Linear(n_embed, head_size, bias=False, dtype=torch.float)
        self.query = nn.Linear(n_embed, head_size, bias=False, dtype=torch.float) # (32,16)
        self.value = nn.Linear(n_embed, head_size,bias=False, dtype=torch.float) # (32,16)
        self.register_buffer("tril", torch.tril(torch.ones(size=(block_size,block_size))))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        wei = q @ k.transpose(-2,-1) * self.head_size**(-0.5)
        wei = wei.masked_fill(self.tril[:T,:T] == 0,float('-inf'))
        wei = F.softmax(wei, dim = -1)
        wei = self.dropout(wei)
        out = wei @ v
        return out

class Block(nn.Module):
    def __init__(self, n_heads, n_embed):
        super().__init__()
        self.multihead_attention = MultiheadAttention(n_heads, n_embed//n_heads)
        self.ff = MLP(n_embed)

    def forward(self, x):
        out = self.multihead_attention(x)
        res = out + x
        out = self.ff(res)
        out = out + res
        return out

class LM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # Tokens are embedded to an embedding dimension first (Like a look up table)
        self.emb = nn.Embedding(num_embeddings=vocab_size, embedding_dim=n_embed)
        # Position info is also looked up here
        self.pos = nn.Embedding(num_embeddings=block_size, embedding_dim=n_embed)
        self.attention_block = Block(4,n_embed)
        self.linear = nn.Linear(n_embed, vocab_size) 

    def forward(self, idx, y = None):
        B,T = idx.shape
        token_emb = self.emb(idx)
        position_emb = self.pos(torch.arange(T))
        x = token_emb + position_emb
        # x = self.self_attention(x)
        # x = self.multihead_attention(x)
        # x = self.ff(x)
        x = self.attention_block(x)
        logits = self.linear(x)

        if y is None:
            loss = None
        else:
            B,T,C = logits.shape # Batch, Time and Channels or Dims
            logits = logits.view(B*T, C)
            y = y.view(B*T)
            loss = F.cross_entropy(logits,y)
        return logits, loss

    def generate(self, idx, max_tokens = 1):
        for _ in range(max_tokens):
            idx_cond = idx[:, -block_size:]

            logits, loss = self(idx_cond)
            logits = logits[:,-1,:] #T dimension set to -1 (B,C)
            prob = F.softmax(logits, dim = -1) # Compute softmax along the last dimension (Channels dimention) (B,C)
            idx_next = torch.multinomial(input=prob, num_samples=1, replacement=True) #Sample the next index based on probability
            idx = torch.cat((idx, idx_next), dim=1) # Concat the generated output
        return idx


# Training loop

model = LM(vocab_size)

optim = torch.optim.AdamW(model.parameters(), lr=lr)

batch_size = 32
for step in range(epochs):
    x,y = get_data(train_set,8,batch_size) # Get train data block
    logits, loss = model(x,y) # Forward pass
    optim.zero_grad(set_to_none=True) # Reset gradients, set them to None
    loss.backward() # Compute gradients
    optim.step() # Update weights
    if(step % 500) == 0:
        x_val,y_val = get_data(val_set,8,batch_size) # Get validation data block
        _, val_loss = model(x_val,y_val) # Forward pass
        print(f"Step {step}: Train loss {loss.item()}, Val loss {val_loss.item()}")


# Generate text
input = torch.zeros(size=(1,1), dtype=torch.long)
l = model.generate(input, max_tokens=1000)

# print it
print(decode(l.tolist()[0]))