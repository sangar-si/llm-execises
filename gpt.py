import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from transformer import *
torch.manual_seed(1337)

# Hyper parameters
num_heads = 4
batch_size = 8
d_model = 32
context_length = 64
lr = 1e-3
epochs = 5000
dropout = 0.2

# Data operations
with open('input.txt','r', encoding="utf-8") as f:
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


class LM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # Tokens are embedded to an embedding dimension first (Like a look up table)
        self.emb = nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model)
        # Position info is also looked up here
        self.pos = nn.Embedding(num_embeddings=context_length, embedding_dim=d_model)
        self.attention_block = AttentionBlock(num_heads, d_model, context_length)
        self.layernorm_final = LayerNorm(d_model)
        self.linear = nn.Linear(d_model, vocab_size) 

    def forward(self, idx, y = None):
        B,T = idx.shape
        token_emb = self.emb(idx)
        position_emb = self.pos(torch.arange(T, device=idx.device))
        x = token_emb + position_emb
        x = self.attention_block(x)
        logits = self.linear(self.layernorm_final(x))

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
            idx_cond = idx[:, -context_length:]

            logits, loss = self(idx_cond)
            logits = logits[:,-1,:] #T dimension set to -1 (B,C)
            prob = F.softmax(logits, dim = -1) # Compute softmax along the last dimension (Channels dimention) (B,C)
            idx_next = torch.multinomial(input=prob, num_samples=1, replacement=True) #Sample the next index based on probability
            idx = torch.cat((idx, idx_next), dim=1) # Concat the generated output
        return idx


# Training loop

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")

model = LM(vocab_size).to(device)
print("Model in in device: ", device)


optim = torch.optim.AdamW(model.parameters(), lr=lr)

batch_size = 32
for step in range(epochs):
    x,y = get_data(train_set,8,batch_size) # Get train data block
    x = x.to(device)
    y = y.to(device)
    logits, loss = model(x,y) # Forward pass
    optim.zero_grad(set_to_none=True) # Reset gradients, set them to None
    loss.backward() # Compute gradients
    optim.step() # Update weights
    if(step % 500) == 0:
        x_val,y_val = get_data(val_set,8,batch_size) # Get validation data block
        x_val = x_val.to(device)
        y_val = y_val.to(device)
        _, val_loss = model(x_val,y_val) # Forward pass
        val_loss = val_loss.detach().cpu()
        loss = loss.detach().cpu()
        print(f"Step {step}: Train loss {loss.item()}, Val loss {val_loss.item()}")


# Generate text
input = torch.zeros(size=(1,1), dtype=torch.long)
input = input.to(device)
l = model.generate(input, max_tokens=1000)

# print it
l = l.cpu()
print(decode(l.tolist()[0]))