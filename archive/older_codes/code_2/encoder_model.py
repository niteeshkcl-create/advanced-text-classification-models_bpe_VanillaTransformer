#!/usr/bin/env python
# coding: utf-8
import sys
sys.stdout.flush() # Ensure output is sent immediately to the console for real-time monitoring

"""
=============================================================
Encoder-Only Transformer for Sentence Naturalness Detection
=============================================================

Built ENTIRELY from scratch using PyTorch (no HuggingFace, no pretrained weights).

This script implements a character-level Transformer Encoder. 
The goal is to classify whether a sentence is "Natural" or "Corrupted".

KEY ARCHITECTURAL COMPONENTS:
1. CharTokenizer: Converts text into a sequence of integer IDs.
2. Positional Encoding: Injects spatial information (word order) into the model.
3. Multi-Head Self-Attention: Allows tokens to interact and weigh their neighbors.
4. Transformer Encoder Blocks: Stacked layers of attention and feed-forward networks.
5. Classification Head: Leverages the [CLS] token representation for binary classification.

PERFORMANCE LOGIC:
- We train on the full training set (950k natural pairs = 1.9M total samples).
- We validate using the exact same 50k pair split as the N-Gram baseline.
"""

import math
import random
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from collections import Counter

# ============================================================
# 0. CONFIGURATION
# ============================================================

CONFIG = {
    # File paths for training and testing data
    'train_path': '../challenge-data/train.txt',
    'test_path':  '../challenge-data/test.rand.txt',

    # Data handling settings
    'max_train_lines': None,    # Use all available data (None = 100% of 95% split)
    'val_split':        0.05,   # Fixed 5% validation split for fair comparison with n-gram
    'max_seq_len':      256,    # Fixed sentence length; shorter are padded, longer are truncated

    # Model Architecture Parameters
    'd_model':    128,    # Dimension of the character embeddings and hidden states
    'num_heads':  4,      # Parallel attention heads (128 / 4 = 32 dimensions per head)
    'num_layers': 2,      # Number of stacked transformer encoder blocks
    'd_ff':       512,    # Hidden dimension of the feed-forward network (usually 4 * d_model)
    'dropout':    0.1,    # Probability of zeroing out neurons for regularization

    # Training Hyperparameters
    'batch_size': 128,    # Number of samples per gradient update
    'epochs':     2,      # Number of full passes through the training data
    'lr':         1e-4,   # Initial learning rate for AdamW
    'seed':       42,     # Fixed seed for data splitting and weight initialization

    # Output paths
    'output_file':      'part1_encoder.txt',  # Final predictions for test set
    'model_save_path':  'encoder_model.pt',   # Saved model weights/checkpoint
    'plot_save_path':   'encoder_results.png', # Training curve visualization
}

# Set seeds for deterministic results across runs
random.seed(CONFIG['seed'])
np.random.seed(CONFIG['seed'])
torch.manual_seed(CONFIG['seed'])

# Automatically select GPU (CUDA) if available, otherwise fall back to CPU
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[Config] Device: {DEVICE}")
n_lines = CONFIG['max_train_lines']
print(f"[Config] Training lines: {'ALL (full 95% split)' if n_lines is None else str(n_lines)}")
sys.stdout.flush()


# ============================================================
# 1. DATA LOADING
# ============================================================

def load_data(file_path):
    """
    Reads the text file and returns a list of cleaned lines.
    Handles potential encoding errors (Latin-1 fallback).
    """
    try:
        # Standard UTF-8 reading
        with open(file_path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]
    except UnicodeDecodeError:
        # Fallback for weird characters in the corpus
        print(f"  Warning: UTF-8 failed for {file_path}, trying latin-1...")
        with open(file_path, 'r', encoding='latin-1') as f:
            return [line.strip() for line in f if line.strip()]

print("\n[1/5] Loading data...")
sys.stdout.flush()
raw_train_data = load_data(CONFIG['train_path']) # Full train.txt
test_data      = load_data(CONFIG['test_path'])  # Full test.rand.txt

print(f"  Total training lines: {len(raw_train_data):,}")

# Split the training data into Train (95%) and Validation (5%)
val_split_idx = int(len(raw_train_data) * (1 - CONFIG['val_split']))
train_lines   = raw_train_data[:val_split_idx]
val_lines     = raw_train_data[val_split_idx:]

print(f"  Train lines: {len(train_lines):,} | Val pairs: {len(val_lines):,}")


# ============================================================
# 2. CHARACTER-LEVEL TOKENIZER
# ============================================================

class CharTokenizer:
    """
    Custom Character-level Tokenizer.
    Converts string sequences like "hello" to integer IDs [12, 5, 23, 23, 19].
    Why: Faster and more robust than word-level for spelling-heavy tasks.
    """
    PAD_TOKEN = '<PAD>' # Index 0: For aligning sentences of different lengths
    UNK_TOKEN = '<UNK>' # Index 1: For characters not seen in training
    CLS_TOKEN = '<CLS>' # Index 2: Special token representing global sentence state

    def __init__(self):
        self.char2idx  = {} # Mapping: 'a' -> 5
        self.idx2char  = {} # Mapping: 5 -> 'a'
        self.vocab_size = 0

    def build_vocab(self, sentences, max_vocab=512):
        """Builds a character map based on frequency in the training set."""
        counter = Counter()
        for s in sentences:
            counter.update(s) # Tally every character frequency

        # Insert specials first, then most common characters
        specials = [self.PAD_TOKEN, self.UNK_TOKEN, self.CLS_TOKEN]
        chars    = specials + [c for c, _ in counter.most_common(max_vocab - len(specials))]

        self.char2idx  = {c: i for i, c in enumerate(chars)}
        self.idx2char  = {i: c for i, c in enumerate(chars)}
        self.vocab_size = len(chars)
        return self

    def encode(self, sentence, max_len):
        """Encodes string to IDs: [CLS] + IDS + [PAD]... up to max_len."""
        cls_id = self.char2idx[self.CLS_TOKEN]
        pad_id = self.char2idx[self.PAD_TOKEN]
        unk_id = self.char2idx[self.UNK_TOKEN]

        ids  = [cls_id] + [self.char2idx.get(c, unk_id) for c in sentence]
        ids  = ids[:max_len]                          # Truncate if too long
        ids += [pad_id] * (max_len - len(ids))        # Fill with padding if too short
        return ids

print("\n[2/5] Building tokenizer...")
sys.stdout.flush()

# Prepare strings to extract the vocabulary from
sample_for_vocab = train_lines[:CONFIG['max_train_lines']] if CONFIG['max_train_lines'] else train_lines
vocab_sentences  = []
for line in sample_for_vocab:
    parts = line.split('\t')
    if len(parts) >= 2:
        vocab_sentences.append(parts[0]) # Column 1 (Natural)
        vocab_sentences.append(parts[1]) # Column 2 (Corrupted)

tokenizer = CharTokenizer().build_vocab(vocab_sentences)
CONFIG['vocab_size'] = tokenizer.vocab_size
print(f"  Vocabulary size: {tokenizer.vocab_size} characters")


# ============================================================
# 3. PYTORCH DATASET (EAGER)
# ============================================================

class SentencePairDataset(Dataset):
    """
    Pre-tokenizes all 1.9M samples upfront into a memory-mapped numpy array.
    This optimization makes training orders of magnitude faster on CPU by removing
    the per-batch string-to-ID overhead.
    """
    def __init__(self, lines, tokenizer, max_len, max_lines=None):
        lines_to_use = lines[:max_lines] if max_lines else lines
        raw, labels = [], []
        for line in lines_to_use:
            parts = line.split('\t')
            if len(parts) >= 2:
                raw.append(parts[0]);  labels.append(1.0) # Label: 1 (Natural)
                raw.append(parts[1]);  labels.append(0.0) # Label: 0 (Corrupted)

        n = len(raw)
        print(f"  Pre-tokenizing {n:,} samples (Eager Mode)...")
        sys.stdout.flush()

        # Allocate memory for the entire dataset upfront
        self.ids = np.empty((n, max_len), dtype=np.int16)
        log_every = max(n // 10, 1)
        for i, sent in enumerate(raw):
            self.ids[i] = tokenizer.encode(sent, max_len)
            if (i + 1) % log_every == 0:
                print(f"    {i+1:,}/{n:,} done...")
                sys.stdout.flush()

        self.labels = np.array(labels, dtype=np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Fetching a single sample as a PyTorch tensor
        return (torch.tensor(self.ids[idx], dtype=torch.long),
                torch.tensor(self.labels[idx], dtype=torch.float))


# ============================================================
# 4. ARCHITECTURE — POSITIONAL ENCODING
# ============================================================

class PositionalEncoding(nn.Module):
    """
    Injects the "order" of characters into the Transformer.
    Formula: sin/cos functions of different frequencies.
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    def __init__(self, d_model, max_len, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe       = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # Denominator scaling for frequencies: 10000^(2i/d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term) # Even indices
        pe[:, 1::2] = torch.cos(position * div_term) # Odd indices
        pe = pe.unsqueeze(0) # Shape (1, max_len, d_model) for batch broadcasting
        self.register_buffer('pe', pe) # Persist as state but not as a trainable parameter

    def forward(self, x):
        # Simply add the positional encoding constants to the word embeddings
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ============================================================
# 5. ARCHITECTURE — MULTI-HEAD SELF-ATTENTION
# ============================================================

class MultiHeadSelfAttention(nn.Module):
    """
    Core Attention Mechanism.
    Formula: Softmax( (Q * K^T) / sqrt(d_k) ) * V
    Intuition: Each token calculates how much it should 'pay attention' to every other token.
    """
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.d_head    = d_model // num_heads # Dimensionality per head

        # Query, Key, and Value linear projections
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model) # Output projection
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, S, D = x.size()
        
        # 1. Project through linear layers and reshape for multiple heads
        Q = self.W_q(x).view(B, S, self.num_heads, self.d_head).transpose(1, 2)
        K = self.W_k(x).view(B, S, self.num_heads, self.d_head).transpose(1, 2)
        V = self.W_v(x).view(B, S, self.num_heads, self.d_head).transpose(1, 2)

        # 2. Score calculation: Query dot-product with Key
        scale  = math.sqrt(self.d_head)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale 

        # 3. Masking: Ignore <PAD> tokens in attention by setting them to -infinity
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        # 4. Softmax → Attention Weights
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # 5. Weighted sum of Values and concatenation of heads
        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, S, D)
        return self.W_o(out)


# ============================================================
# 6. ARCHITECTURE — ENCODER & FULL MODEL
# ============================================================

class EncoderBlock(nn.Module):
    """Single layer of Transformer: Attention + Feed-Forward."""
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1     = nn.LayerNorm(d_model)
        self.norm2     = nn.LayerNorm(d_model)
        self.attention = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(), # Smoother ReLU
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, mask=None):
        # Attention with Residual Connection (Post-LN block)
        x = x + self.attention(self.norm1(x), mask)
        # FFN with Residual Connection
        x = x + self.ffn(self.norm2(x))
        return x

class SentenceEncoder(nn.Module):
    """The master model class."""
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, max_len, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc   = PositionalEncoding(d_model, max_len, dropout)
        
        self.layers = nn.ModuleList([EncoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm   = nn.LayerNorm(d_model)
        
        # Classification MLP: Uses the 0-th token ([CLS]) as the summary vector
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, input_ids, mask=None):
        x = self.pos_enc(self.embedding(input_ids))
        for layer in self.layers:
            x = layer(x, mask)
        # Extract [CLS] state, normalize, and classify
        return self.classifier(self.norm(x)[:, 0, :]).squeeze(-1)

    @torch.no_grad()
    def score(self, input_ids, mask=None):
        return torch.sigmoid(self.forward(input_ids, mask))


# ============================================================
# 7. HELPERS & LOOPS
# ============================================================

def make_pad_mask(input_ids):
    # Generates a mask that is 0 for <PAD> positions and 1 otherwise
    return (input_ids != 0).unsqueeze(1).unsqueeze(2)

def train_one_epoch(model, loader, optimizer, criterion, scheduler, device, epoch):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    n_batches = len(loader)
    log_every = max(n_batches // 10, 1)

    for step, (ids, labels) in enumerate(loader, 1):
        ids, labels = ids.to(device), labels.to(device)
        mask = make_pad_mask(ids).to(device)

        optimizer.zero_grad()
        logits = model(ids, mask)
        loss   = criterion(logits, labels) # BCEWithLogits calculates sigmoid + BCE
        loss.backward()

        nn.utils.clip_grad_norm_(model.parameters(), 1.0) # Prevent gradient explosion
        optimizer.step()
        scheduler.step() # Decay learning rate

        total_loss += loss.item()
        correct    += ((torch.sigmoid(logits) > 0.5).float() == labels).sum().item()
        total      += labels.size(0)

        if step % log_every == 0:
            print(f"  Epoch {epoch} | step {step}/{n_batches} | loss={total_loss/step:.4f} | acc={correct/total:.4f}")
            sys.stdout.flush()

    return total_loss / n_batches, correct / total

@torch.no_grad()
def evaluate_pairs(model, lines, tokenizer, max_len, device, max_pairs=None):
    """Benchmarks model on sentence PAIRS (pick the higher score)."""
    model.eval()
    correct, total = 0, 0
    eval_lines = lines[:max_pairs] if max_pairs else lines

    for line in eval_lines:
        parts = line.split('\t')
        if len(parts) < 2: continue
        
        # Encode both sentences
        ids_a = torch.tensor(tokenizer.encode(parts[0], max_len), dtype=torch.long).unsqueeze(0).to(device)
        ids_b = torch.tensor(tokenizer.encode(parts[1], max_len), dtype=torch.long).unsqueeze(0).to(device)
        
        # Score both
        score_a = model.score(ids_a, make_pad_mask(ids_a)).item()
        score_b = model.score(ids_b, make_pad_mask(ids_b)).item()
        
        if score_a > score_b: correct += 1 # Success if Natural > Corrupted
        total += 1
    return correct / total if total > 0 else 0


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

print("\n[3/5] Setup Model...")
train_dataset = SentencePairDataset(train_lines, tokenizer, CONFIG['max_seq_len'])
train_loader  = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)

model = SentenceEncoder(CONFIG['vocab_size'], CONFIG['d_model'], CONFIG['num_heads'],
                        CONFIG['num_layers'], CONFIG['d_ff'], CONFIG['max_seq_len']).to(DEVICE)

optimizer = optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=0.01)
criterion = nn.BCEWithLogitsLoss()
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(train_loader)*CONFIG['epochs'])

# --- RESUME LOGIC ---
start_epoch = 1
history = {'train_loss': [], 'train_acc': [], 'val_acc': []}
if os.path.exists(CONFIG['model_save_path']):
    print(f"  [!] Resuming from checkpoint: {CONFIG['model_save_path']}")
    ckpt = torch.load(CONFIG['model_save_path'], map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    scheduler.load_state_dict(ckpt['scheduler_state_dict'])
    start_epoch = ckpt['epoch'] + 1
    history = ckpt.get('history', history)

print("\n[4/5] Training Loop...")
for epoch in range(start_epoch, CONFIG['epochs'] + 1):
    t0 = time.time()
    loss, acc = train_one_epoch(model, train_loader, optimizer, criterion, scheduler, DEVICE, epoch)
    v_acc = evaluate_pairs(model, val_lines, tokenizer, CONFIG['max_seq_len'], DEVICE, max_pairs=3000)
    
    elapsed = time.time() - t0
    history['train_loss'].append(loss); history['train_acc'].append(acc); history['val_acc'].append(v_acc)
    print(f"  Epoch {epoch} | Loss: {loss:.4f} | Val Pair Acc: {v_acc:.4f} | {elapsed:.1f}s")
    
    # Save checkpoint after every epoch
    torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(),
                'history': history, 'val_acc': v_acc}, CONFIG['model_save_path'])

# --- FINAL EVAL ---
print("\n--- Final Results ---")
final_acc = evaluate_pairs(model, val_lines, tokenizer, CONFIG['max_seq_len'], DEVICE)
print(f"  Full Val Pair Accuracy: {final_acc:.4f} (Baseline: 0.8580)")

print("\n[5/5] Predictions...")
model.eval()
with open(CONFIG['output_file'], 'w') as f:
    for line in test_data:
        parts = line.split('\t')
        id_a = torch.tensor(tokenizer.encode(parts[0], CONFIG['max_seq_len']), dtype=torch.long).unsqueeze(0).to(DEVICE)
        id_b = torch.tensor(tokenizer.encode(parts[1], CONFIG['max_seq_len']), dtype=torch.long).unsqueeze(0).to(DEVICE)
        score_a = model.score(id_a, make_pad_mask(id_a)).item()
        score_b = model.score(id_b, make_pad_mask(id_b)).item()
        f.write(('A' if score_a > score_b else 'B') + '\n')

# Final plot
plt.figure(figsize=(10,4))
plt.plot(history['val_acc'], label='Val Pair Acc')
plt.title('Performance Over Time'); plt.legend(); plt.savefig(CONFIG['plot_save_path'])
print(f"Done! Plot: {CONFIG['plot_save_path']}, Summary: report.md")
