import torch
import torch.nn as nn
import math
import random
import numpy as np
import os
from collections import Counter

# ============================================================
# CONFIGURATION (Exact same as code_2/encoder_model.py)
# ============================================================
CONFIG = {
    'train_path': 'challenge-data/train.txt',
    'val_path': 'alpha_val.txt',
    'max_seq_len': 256,
    'd_model': 128,
    'num_heads': 4,
    'num_layers': 2,
    'd_ff': 512,
    'dropout': 0.1,
    'seed': 42,
}

if not os.path.exists(CONFIG['train_path']):
    CONFIG['train_path'] = '../challenge-data/train.txt'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
# CLASSES (Copied from code_2/encoder_model.py for loading)
# ============================================================

class CharTokenizer:
    PAD_TOKEN = '<PAD>'
    UNK_TOKEN = '<UNK>'
    CLS_TOKEN = '<CLS>'

    def __init__(self):
        self.char2idx  = {}
        self.idx2char  = {}
        self.vocab_size = 0

    def build_vocab(self, sentences, max_vocab=512):
        counter = Counter()
        for s in sentences:
            counter.update(s)
        specials = [self.PAD_TOKEN, self.UNK_TOKEN, self.CLS_TOKEN]
        chars    = specials + [c for c, _ in counter.most_common(max_vocab - len(specials))]
        self.char2idx  = {c: i for i, c in enumerate(chars)}
        self.idx2char  = {i: c for i, c in enumerate(chars)}
        self.vocab_size = len(chars)
        return self

    def encode(self, sentence, max_len):
        cls_id = self.char2idx[self.CLS_TOKEN]
        pad_id = self.char2idx[self.PAD_TOKEN]
        unk_id = self.char2idx[self.UNK_TOKEN]
        ids  = [cls_id] + [self.char2idx.get(c, unk_id) for c in sentence]
        ids  = ids[:max_len]
        ids += [pad_id] * (max_len - len(ids))
        return ids

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.d_head    = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, S, D = x.size()
        Q = self.W_q(x).view(B, S, self.num_heads, self.d_head).transpose(1, 2)
        K = self.W_k(x).view(B, S, self.num_heads, self.d_head).transpose(1, 2)
        V = self.W_v(x).view(B, S, self.num_heads, self.d_head).transpose(1, 2)
        scale  = math.sqrt(self.d_head)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale 
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, S, D)
        return self.W_o(out)

class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1     = nn.LayerNorm(d_model)
        self.norm2     = nn.LayerNorm(d_model)
        self.attention = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
    def forward(self, x, mask=None):
        x = x + self.attention(self.norm1(x), mask)
        x = x + self.ffn(self.norm2(x))
        return x

class SentenceEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, max_len, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc   = PositionalEncoding(d_model, max_len, dropout)
        self.encoder_layers = nn.ModuleList([EncoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm   = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
    def forward(self, input_ids, mask=None):
        x = self.pos_enc(self.embedding(input_ids))
        for layer in self.encoder_layers:
            x = layer(x, mask)
        return self.classifier(self.norm(x)[:, 0, :]).squeeze(-1)

def make_pad_mask(input_ids):
    return (input_ids != 0).unsqueeze(1).unsqueeze(2)

# ============================================================
# EVALUATION LOGIC
# ============================================================

def main():
    print("--- Transformer Alpha Validation ---")
    
    # 1. Load Checkpoint
    checkpoint = torch.load('code_2/encoder_model.pt', map_location=DEVICE)
    tok_dict = checkpoint['tokenizer']
    config = checkpoint['config']
    print(f"Vocab size from checkpoint: {tok_dict['vocab_size']}")

    # 3. Build Model with correct vocab_size
    model = SentenceEncoder(tok_dict['vocab_size'], config['d_model'], config['num_heads'], config['num_layers'], config['d_ff'], config['max_seq_len']).to(DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("Model loaded from code_2/encoder_model.pt")

    # 4. Evaluate on Alpha Val set
    with open('alpha_val.txt', 'r') as f:
        val_lines = [l.strip() for l in f if l.strip()]
    
    # Setup dict-based encoding logic
    char2idx = tok_dict['char2idx']
    cls_id = char2idx['<CLS>']
    pad_id = char2idx['<PAD>']
    unk_id = char2idx['<UNK>']
    max_len = config['max_seq_len']

    print(f"Evaluating on {len(val_lines)} pairs...")
    correct = 0
    total = 0
    with torch.no_grad():
        for line in val_lines[:5000]: # Standardized 5000 for alpha comparison speed
            parts = line.split('\t')
            if len(parts) < 2: continue
            
            # Local encode function
            def encode_local(s):
                ids = [cls_id] + [char2idx.get(c, unk_id) for c in s]
                ids = ids[:max_len]
                ids += [pad_id] * (max_len - len(ids))
                return ids

            ids_a = torch.tensor([encode_local(parts[0])]).to(DEVICE)
            ids_b = torch.tensor([encode_local(parts[1])]).to(DEVICE)
            
            score_a = torch.sigmoid(model(ids_a, make_pad_mask(ids_a).to(DEVICE))).item()
            score_b = torch.sigmoid(model(ids_b, make_pad_mask(ids_b).to(DEVICE))).item()
            
            if score_a > score_b:
                correct += 1
            total += 1
            
    accuracy = (correct / total) * 100
    print(f"\nTransformer Alpha Accuracy: {accuracy:.2f}%")

if __name__ == "__main__":
    main()
