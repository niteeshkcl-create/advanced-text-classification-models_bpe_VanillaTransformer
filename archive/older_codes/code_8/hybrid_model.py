#!/usr/bin/env python
# coding: utf-8
import sys
import os
import math
import time
import random
import numpy as np
import string
import json
import pickle
from collections import Counter, defaultdict

"""
=============================================================
Hybrid Model: BoW + N-Gram + Linguistic Features (From Scratch)
=============================================================
"""

# ============================================================
# 0. CONFIGURATION
# ============================================================

CONFIG = {
    'train_path': '../challenge-data/train.txt',
    'test_path':  '../challenge-data/test.rand.txt',
    'val_split':  0.1, # 10% validation for comparison
    'bow_vocab_size': 10000,
    'ngram_n': 9,
    'ngram_k': 0.1, # Optimized smoothing
    'lr': 0.1,
    'epochs': 1,
    'batch_size': 1024,
    'output_file': 'code_4/part1.txt',
}

# ============================================================
# 1. N-GRAM COMPONENT (N=9, k=0.1)
# ============================================================

class CharNGramModel:
    def __init__(self, n, k=0.1):
        self.n = n
        self.k = k
        self.ngram_counts = defaultdict(Counter)
        self.context_counts = Counter()
        self.vocab = set()

    def train(self, sentences):
        self.vocab.add('<s>'); self.vocab.add('</s>')
        for s in sentences:
            self.vocab.update(s)
            padded = ('<s>' * (self.n - 1)) + s + '</s>'
            for i in range(len(padded) - self.n + 1):
                ngram = padded[i : i + self.n]
                self.ngram_counts[ngram[:-1]][ngram[-1]] += 1
                self.context_counts[ngram[:-1]] += 1

    def get_log_prob_score(self, sentence):
        log_p = 0.0
        padded = ('<s>' * (self.n - 1)) + sentence + '</s>'
        v_size = len(self.vocab)
        N = len(padded) - self.n + 1
        if N <= 0: return -10.0
        for i in range(N):
            ctx = padded[i : i+self.n-1]
            char = padded[i+self.n-1]
            prob = (self.ngram_counts[ctx][char] + self.k) / (self.context_counts[ctx] + self.k * v_size)
            log_p += math.log(prob)
        return log_p / N

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump({
                'n': self.n,
                'k': self.k,
                'ngram_counts': dict(self.ngram_counts),
                'context_counts': dict(self.context_counts),
                'vocab': self.vocab
            }, f)

    def load(self, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.n = data['n']
            self.k = data['k']
            self.ngram_counts = defaultdict(Counter, data['ngram_counts'])
            self.context_counts = Counter(data['context_counts'])
            self.vocab = data['vocab']

# ============================================================
# 2. BoW COMPONENT
# ============================================================

class BOWVectorizer:
    def __init__(self, max_features=5000):
        self.max_features = max_features
        self.vocab = {}
        self.punctuation = set(string.punctuation)

    def _normalize(self, text):
        text = text.lower()
        tokens = text.split()
        cleaned = []
        for t in tokens:
            t_strip = "".join(c for c in t if c not in self.punctuation)
            if t_strip: cleaned.append(t_strip)
        return cleaned

    def fit(self, sentences):
        counts = Counter()
        for s in sentences:
            counts.update(self._normalize(s))
        top_words = [w for w, _ in counts.most_common(self.max_features)]
        self.vocab = {w: i for i, w in enumerate(top_words)}

    def transform_single(self, text):
        vector = np.zeros(self.max_features, dtype=np.float32)
        tokens = self._normalize(text)
        for t in tokens:
            if t in self.vocab:
                vector[self.vocab[t]] += 1.0
        return vector

    def save(self, path):
        with open(path, 'w') as f:
            json.dump(self.vocab, f)

    def load(self, path):
        with open(path, 'r') as f:
            self.vocab = json.load(f)

# ============================================================
# 3. LINGUISTIC HEURISTICS
# ============================================================

def get_linguistic_features(text):
    if not text: return [0.0] * 10
    length = len(text)
    words = text.split()
    w_count = len(words)
    f1 = sum(1 for i in range(1, length) if text[i].isupper() and text[i-1].islower())
    f2 = sum(1 for c in text if not c.isalnum() and not c.isspace()) / length
    f3 = sum(1 for c in text if c.isspace()) / length
    f4 = length / w_count if w_count > 0 else 0.0
    max_rep = 1; cur = 1
    for i in range(1, length):
        if text[i] == text[i-1]: cur += 1; max_rep = max(max_rep, cur)
        else: cur = 1
    f5 = max_rep / length
    f6 = sum(1 for c in text if c.isdigit()) / length
    f7 = sum(1 for c in text if c.isalpha()) / length
    f8 = math.log10(length + 1)
    f9 = sum(1 for c in text if c.isupper()) / length
    f10 = w_count / 100.0
    return [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10]

# ============================================================
# 4. LOGISTIC REGRESSION
# ============================================================

class LogisticRegressionSGD:
    def __init__(self, d):
        self.w = np.zeros(d)
        self.b = 0.0

    def sigmoid(self, z):
        z = np.clip(z, -100, 100)
        return 1 / (1 + np.exp(-z))

    def update(self, X, y, lr):
        z = np.dot(X, self.w) + self.b
        y_hat = self.sigmoid(z)
        error = y_hat - y
        dw = np.dot(X.T, error) / len(y)
        db = np.mean(error)
        self.w -= lr * dw
        self.b -= lr * db
        return np.mean(- (y * np.log(y_hat + 1e-15) + (1-y) * np.log(1-y_hat + 1e-15)))

    def predict(self, X):
        return self.sigmoid(np.dot(X, self.w) + self.b)

    def save(self, path):
        np.savez(path, w=self.w, b=self.b)

    def load(self, path):
        data = np.load(path)
        self.w = data['w']
        self.b = data['b']

# ============================================================
# 5. MASTER EXECUTION
# ============================================================

def load_text(path):
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            return [line.strip() for line in f if line.strip()]
    except:
        with open(path, 'r', encoding='latin-1', errors='replace') as f:
            return [line.strip() for line in f if line.strip()]

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--save', type=str)
    parser.add_argument('--load', type=str)
    parser.add_argument('--eval', type=str)
    args = parser.parse_args()

    print("--- Hybrid Model (BoW + N-gram + Structural) ---")
    ngram = CharNGramModel(n=CONFIG['ngram_n'])
    bow = BOWVectorizer(max_features=CONFIG['bow_vocab_size'])
    total_dims = CONFIG['bow_vocab_size'] + 1 + 10
    model = LogisticRegressionSGD(total_dims)
    means, stds = None, None

    if args.load:
        print(f"Loading model from {args.load}...")
        ngram.load(args.load + ".ngram")
        bow.load(args.load + ".bow")
        model.load(args.load + ".lr.npz")
        params = np.load(args.load + ".params.npz")
        means, stds = params['means'], params['stds']

    if args.train:
        lines = load_text(CONFIG['train_path'])
        random.seed(42) # Ensure both models see same split
        random.shuffle(lines)
        
        split_idx = int(len(lines) * (1 - CONFIG['val_split']))
        train_lines = lines[:split_idx]
        val_lines = lines[split_idx:]
        
        print(f"Dataset: {len(train_lines)} train, {len(val_lines)} val")
        
        train_nat = [l.split('\t')[0] for l in train_lines if '\t' in l]
        ngram.train(train_nat)
        bow.fit(train_nat)
        
        # Scaling
        sample_indices = random.sample(range(len(train_nat)), 10000)
        sample_feats = []
        for i in sample_indices:
            text = train_nat[i]
            f = np.concatenate([bow.transform_single(text), [ngram.get_log_prob_score(text)], get_linguistic_features(text)])
            sample_feats.append(f)
        mat = np.array(sample_feats)
        means = np.mean(mat, axis=0)
        stds = np.std(mat, axis=0) + 1e-9

        # Train LR
        indices = list(range(len(train_lines)))
        random.shuffle(indices)
        batch_X, batch_y = [], []
        epoch_loss = 0
        for step, idx in enumerate(indices):
            parts = train_lines[idx].split('\t')
            if len(parts) < 2: continue
            batch_X.append((np.concatenate([bow.transform_single(parts[0]), [ngram.get_log_prob_score(parts[0])], get_linguistic_features(parts[0])]) - means) / stds)
            batch_y.append(1.0)
            batch_X.append((np.concatenate([bow.transform_single(parts[1]), [ngram.get_log_prob_score(parts[1])], get_linguistic_features(parts[1])]) - means) / stds)
            batch_y.append(0.0)
            if len(batch_X) >= CONFIG['batch_size']:
                loss = model.update(np.array(batch_X), np.array(batch_y), CONFIG['lr'])
                epoch_loss += loss
                if (step // (CONFIG['batch_size']//2)) % 500 == 0:
                    sys.stdout.write(f"\rStep {step}/{len(train_lines)} - Loss: {loss:.4f}")
                    sys.stdout.flush()
                batch_X, batch_y = [], []
        
        print(f"\nTraining Complete. Average Loss: {epoch_loss/step:.4f}")

        # Validation Evaluation
        print("Evaluating on validation set...")
        correct = 0
        total = 0
        # Use a subset of validation for speed if it's very large, or full if reasonable
        eval_subset = val_lines[:20000] 
        for line in eval_subset:
            parts = line.split('\t')
            if len(parts) < 2: continue
            f_a = (np.concatenate([bow.transform_single(parts[0]), [ngram.get_log_prob_score(parts[0])], get_linguistic_features(parts[0])]) - means) / stds
            f_b = (np.concatenate([bow.transform_single(parts[1]), [ngram.get_log_prob_score(parts[1])], get_linguistic_features(parts[1])]) - means) / stds
            if model.predict(f_a) > model.predict(f_b): correct += 1
            total += 1
        print(f"Validation Accuracy: {correct/total*100:.2f}%")

        if args.save:
            print(f"Saving model to {args.save}...")
            ngram.save(args.save + ".ngram")
            bow.save(args.save + ".bow")
            model.save(args.save + ".lr.npz")
            np.savez(args.save + ".params.npz", means=means, stds=stds)

    if args.eval:
        print(f"Evaluating {args.eval}...")
        eval_lines = load_text(args.eval)
        correct = 0
        total = 0
        for line in eval_lines:
            parts = line.split('\t')
            if len(parts) < 2: continue
            f_a = (np.concatenate([bow.transform_single(parts[0]), [ngram.get_log_prob_score(parts[0])], get_linguistic_features(parts[0])]) - means) / stds
            f_b = (np.concatenate([bow.transform_single(parts[1]), [ngram.get_log_prob_score(parts[1])], get_linguistic_features(parts[1])]) - means) / stds
            if model.predict(f_a) > model.predict(f_b): correct += 1
            total += 1
        print(f"  Accuracy: {correct/total*100:.2f}%")

if __name__ == "__main__":
    main()
