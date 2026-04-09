#!/usr/bin/env python
# coding: utf-8
import sys
import os
import math
import time
import random
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

"""
=============================================================
Logistic Regression from Scratch (Advanced Features)
=============================================================

This model follows the 'Linguistic Heuristics' strategy.
It includes:
1. Lexicon-based features (derived from P(w|Natural) / P(w|Ruined))
2. Pronoun tracking (authorship/style signals)
3. Structural features (punctuation, capitalization, repetition)
4. Logarithmic document scale

FORMULAS:
- P(w|C) = (Count(w, C) + 1) / (TotalWords(C) + VocabSize)  # Laplace Smoothing
- Natural Ratio = P(w|Natural) / P(w|Ruined)
- Feature Scaling: Min-Max Normalization to [0, 1]
"""

# ============================================================
# 0. CONFIGURATION
# ============================================================

CONFIG = {
    'train_path': '../challenge-data/train.txt',
    'test_path':  '../challenge-data/test.rand.txt',
    'val_split':  0.05,
    'learning_rate': 1.0,  # Higher LR for simpler model
    'epochs': 100,
    'batch_size': 2048,
    'output_file': 'part1_logistic.txt',
}

# Lexicon storage (global for easy access in extract_features)
ENGLISH_LEXICON = set()
CORRUPTION_LEXICON = set()

PRONOUNS = {'i', 'me', 'my', 'you', 'your', 'we', 'us', 'our', 'he', 'him', 'his', 'she', 'her', 'they', 'them'}

FEATURE_NAMES = [
    "Natural Score", "Ruined Score", "Pronoun Count", "Has Exclamation",
    "Has No", "Log Doc Scale", "Punctuation Ratio", "Internal Caps",
    "Avg Word Len", "Digit Density", "Whitespace Ratio", "Char Repetition",
    "Odd Punct Spacing", "Alpha Ratio", "Cap Ratio"
]

# ============================================================
# 1. LEXICON BUILDING
# ============================================================

def build_lexicons(train_lines):
    """
    Analyzes 1M lines to find words highly indicative of natural vs ruined text.
    Ratio > 2.0 -> English Lexicon
    Ratio < 0.5 -> Corruption Lexicon
    """
    print("\n[1/5] Building Lexicons from scratch...")
    sys.stdout.flush()
    
    nat_counts = Counter()
    rui_counts = Counter()
    nat_total = 0
    rui_total = 0
    
    for line in train_lines:
        parts = line.split('\t')
        if len(parts) >= 2:
            # Natural column
            words_nat = parts[0].lower().split()
            nat_counts.update(words_nat)
            nat_total += len(words_nat)
            
            # Ruined column
            words_rui = parts[1].lower().split()
            rui_counts.update(words_rui)
            rui_total += len(words_rui)
            
    # Calculate ratios with Laplace smoothing
    vocab = set(nat_counts.keys()) | set(rui_counts.keys())
    print(f"  Vocab size for lexicon: {len(vocab):,}")
    
    for word in vocab:
        # P(w | Natural)
        p_nat = (nat_counts[word] + 1) / (nat_total + len(vocab))
        # P(w | Ruined)
        p_rui = (rui_counts[word] + 1) / (rui_total + len(vocab))
        
        ratio = p_nat / p_rui
        
        # Lower thresholds to catch more signal
        if ratio > 1.2 and nat_counts[word] > 20:
            ENGLISH_LEXICON.add(word)
        elif ratio < 0.8 and rui_counts[word] > 20:
            CORRUPTION_LEXICON.add(word)
            
    print(f"  English Lexicon:    {len(ENGLISH_LEXICON):,} words")
    print(f"  Corruption Lexicon: {len(CORRUPTION_LEXICON):,} words")
    sys.stdout.flush()

# ============================================================
# 2. FEATURE EXTRACTION
# ============================================================

def extract_features(text):
    """
    Converts a string into a 15-dimensional vector of linguistic signals.
    """
    if not text:
        return [0.0] * 15
    
    length = len(text)
    lower_text = text.lower()
    words = lower_text.split()
    word_count = len(words)
    
    # 1. Natural Score: Count of words in English Lexicon
    f1 = sum(1 for w in words if w in ENGLISH_LEXICON)
    
    # 2. Ruined Score: Count of words in Corruption Lexicon
    f2 = sum(1 for w in words if w in CORRUPTION_LEXICON)
    
    # 3. Pronoun Count: stylistic signal
    f3 = sum(1 for w in words if w in PRONOUNS)
    
    # 4. Keyword Presence: "!"
    f4 = 1.0 if "!" in text else 0.0
    
    # 5. Keyword Presence: "no"
    f5 = 1.0 if "no" in words else 0.0
    
    # 6. Log Document Scale: log10(words + punct + 1)
    punct_count = sum(1 for c in text if not c.isalnum() and not c.isspace())
    f6 = math.log10(word_count + punct_count + 1)
    
    # 7. Punctuation Ratio
    f7 = punct_count / length
    
    # 8. Internal Capitalization: 'hIghlight'
    f8 = sum(1 for i in range(1, length) if text[i].isupper() and text[i-1].islower())
    
    # 9. Avg Word Length
    f3_orig = length / word_count if word_count > 0 else 0.0
    f9 = f3_orig
    
    # 10. Digit Density
    f10 = sum(1 for c in text if c.isdigit()) / length
    
    # 11. Whitespace Ratio
    f11 = sum(1 for c in text if c.isspace()) / length
    
    # 12. Character Repetition
    max_rep = 1
    curr_rep = 1
    for i in range(1, length):
        if text[i] == text[i-1]:
            curr_rep += 1
            max_rep = max(max_rep, curr_rep)
        else:
            curr_rep = 1
    f12 = max_rep / length
    
    # 13. Odd Punctuation Spacing: ' , '
    f13 = sum(1 for i in range(1, length) if not text[i].isalnum() and not text[i].isspace() and text[i-1].isspace())
    
    # 14. Alpha Ratio
    f14 = sum(1 for c in text if c.isalpha()) / length
    
    # 15. Capitalization Ratio
    f15 = sum(1 for c in text if c.isupper()) / length
    
    return [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]

# ============================================================
# 3. DATA HELPERS
# ============================================================

def load_data(file_path):
    print(f"  Reading {file_path}...")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]
    except:
        with open(file_path, 'r', encoding='latin-1') as f:
            return [line.strip() for line in f if line.strip()]

def get_xy(lines):
    X, y = [], []
    log_step = max(len(lines) // 5, 1)
    for i, line in enumerate(lines):
        parts = line.split('\t')
        if len(parts) >= 2:
            X.append(extract_features(parts[0])); y.append(1.0)
            X.append(extract_features(parts[1])); y.append(0.0)
        if (i+1) % log_step == 0:
            print(f"    {100*(i+1)//len(lines)}% extracted...")
            sys.stdout.flush()
    return np.array(X), np.array(y)

# ============================================================
# 4. LOGISTIC REGRESSION CLASS
# ============================================================

class LogisticRegressionFromScratch:
    def __init__(self, n_features):
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.history = []

    def sigmoid(self, z):
        z = np.clip(z, -100, 100)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y, lr=1.0, epochs=100, batch_size=2048):
        m = len(y)
        print(f"\n[3/5] Training (GD, batch={batch_size}, lr={lr})...")
        sys.stdout.flush()
        
        for ep in range(1, epochs + 1):
            idx = np.random.permutation(m)
            X_s, y_s = X[idx], y[idx]
            
            for i in range(0, m, batch_size):
                Xi, yi = X_s[i:i+batch_size], y_s[i:i+batch_size]
                y_hat = self.sigmoid(np.dot(Xi, self.w) + self.b)
                
                error = y_hat - yi
                self.w -= lr * np.dot(Xi.T, error) / len(yi)
                self.b -= lr * np.sum(error) / len(yi)
            
            # Loss on first batch (sampling)
            l = -np.mean(yi * np.log(y_hat + 1e-15) + (1-yi) * np.log(1-y_hat + 1e-15))
            self.history.append(l)
            if ep % 10 == 0 or ep == 1:
                print(f"  Epoch {ep:3d} | Sample Loss: {l:.6f}")
                sys.stdout.flush()

    def predict(self, X):
        return self.sigmoid(np.dot(X, self.w) + self.b)

# ============================================================
# 5. MAIN
# ============================================================

def main():
    print("--- Logistic Regression (Linguistic Features) ---")
    
    # 1. Load and Split
    all_train = load_data(CONFIG['train_path'])
    v_size = int(len(all_train) * CONFIG['val_split'])
    train_lines = all_train[:-v_size]
    val_lines   = all_train[-v_size:]
    
    # 2. Build Lexicons
    build_lexicons(train_lines)
    
    # 3. Features
    print("\n[2/5] Extracting features...")
    X_train, y_train = get_xy(train_lines)
    X_val, y_val = get_xy(val_lines)
    
    # Scaling
    mx = X_train.max(axis=0); mn = X_train.min(axis=0); den = mx - mn + 1e-9
    X_train = (X_train - mn) / den
    X_val   = (X_val - mn) / den
    
    # 4. Train
    model = LogisticRegressionFromScratch(len(FEATURE_NAMES))
    model.fit(X_train, y_train, lr=CONFIG['learning_rate'], epochs=CONFIG['epochs'], batch_size=CONFIG['batch_size'])
    
    # 5. Evaluate Pairs
    print("\n[4/5] Evaluating Pairs...")
    X_nat, _ = get_xy([l.split('\t')[0] + '\t' + 'dummy' for l in val_lines])
    X_rui, _ = get_xy(['dummy' + '\t' + l.split('\t')[1] for l in val_lines])
    
    # Extract only the relevant sides (get_xy produces 2 samples per line)
    X_nat = (X_nat[0::2] - mn) / den
    X_rui = (X_rui[1::2] - mn) / den
    
    s_nat = model.predict(X_nat)
    s_rui = model.predict(X_rui)
    acc = np.mean(s_nat > s_rui)
    print(f"  Val Pair Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    sys.stdout.flush()
    
    # 6. Interpret
    print("\nFeature Importance (Weights):")
    for n, w in sorted(zip(FEATURE_NAMES, model.w), key=lambda x: x[1], reverse=True):
        print(f"  {n:20s}: {w:7.4f}")
    
    # 7. Test Predictions
    print("\n[5/5] Generating final predictions...")
    test_lines = load_data(CONFIG['test_path'])
    X_ta = []; X_tb = []
    for l in test_lines:
        p = l.split('\t')
        X_ta.append(extract_features(p[0]))
        X_tb.append(extract_features(p[1]))
    
    X_ta = (np.array(X_ta) - mn) / den
    X_tb = (np.array(X_tb) - mn) / den
    
    s_a = model.predict(X_ta)
    s_b = model.predict(X_tb)
    
    with open(CONFIG['output_file'], 'w') as f:
        for a, b in zip(s_a, s_b):
            f.write('A\n' if a > b else 'B\n')
    print(f"  Saved to {CONFIG['output_file']}")

if __name__ == "__main__":
    main()
