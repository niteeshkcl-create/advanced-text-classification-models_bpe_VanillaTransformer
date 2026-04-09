#!/usr/bin/env python3
import sys
import os
import math
import random
import numpy as np
import string
from collections import Counter, defaultdict

# --- Reuse Logic from code_4/hybrid_model.py ---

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
        for i in range(N):
            ctx = padded[i : i+self.n-1]
            char = padded[i+self.n-1]
            prob = (self.ngram_counts[ctx][char] + self.k) / (self.context_counts[ctx] + self.k * v_size)
            log_p += math.log(prob)
        return log_p / N if N > 0 else -10.0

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
    def predict(self, X):
        return self.sigmoid(np.dot(X, self.w) + self.b)

def load_data(path, limit=100000):
    lines = []
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for i, line in enumerate(f):
            if i >= limit: break
            lines.append(line.strip())
    return lines

def main():
    print("--- Verifying Challenge Level ---")
    train_path = 'challenge-data/train.txt'
    ruined_path = 'code_4/ruined/part2.txt'

    # Load small subset for faster verification
    print("Loading data...")
    train_lines = load_data(train_path, 50000)
    ruined_lines = load_data(ruined_path, 50000)
    
    train_nat = [l.split('\t')[0] for l in train_lines if '\t' in l]
    
    # 1. Train Sub-models
    print("Training N-gram and BoW components...")
    ngram = CharNGramModel(n=9) # N=9 from Config
    ngram.train(train_nat[:30000])
    bow = BOWVectorizer(max_features=5000)
    bow.fit(train_nat[:30000])
    
    # 2. Scaling
    print("Estimating scaling parameters...")
    sample_feats = []
    for text in train_nat[:5000]:
        f_bow = bow.transform_single(text)
        f_ng = [ngram.get_log_prob_score(text)]
        f_ling = get_linguistic_features(text)
        sample_feats.append(np.concatenate([f_bow, f_ng, f_ling]))
    mat = np.array(sample_feats)
    means = np.mean(mat, axis=0)
    stds = np.std(mat, axis=0) + 1e-9

    def get_vec(text):
        return (np.concatenate([bow.transform_single(text), [ngram.get_log_prob_score(text)], get_linguistic_features(text)]) - means) / stds

    # 3. Train Classifier
    print("Training Logistic Regression classifier on original train.txt pairs...")
    model = LogisticRegressionSGD(5000 + 1 + 10)
    batch_X, batch_y = [], []
    for line in train_lines[20000:40000]:
        parts = line.split('\t')
        if len(parts) < 2: continue
        batch_X.append(get_vec(parts[0]))
        batch_y.append(1.0)
        batch_X.append(get_vec(parts[1]))
        batch_y.append(0.0)
        if len(batch_X) >= 256:
            model.update(np.array(batch_X), np.array(batch_y), 0.1)
            batch_X, batch_y = [], []

    # 4. Evaluate on Original Ruins (Validation set)
    print("\n[Evaluation 1] Performance on Original train.txt Ruins:")
    correct = 0
    total = 0
    for line in train_lines[40000:50000]:
        parts = line.split('\t')
        if len(parts) < 2: continue
        if model.predict(get_vec(parts[0])) > model.predict(get_vec(parts[1])):
            correct += 1
        total += 1
    orig_acc = (correct/total) * 100
    print(f"  Accuracy: {orig_acc:.2f}%")

    # 5. Evaluate on New Ruins (part2.txt)
    print("\n[Evaluation 2] Performance on New part2.txt Ruins:")
    correct = 0
    total = 0
    for line in ruined_lines[40000:50000]:
        parts = line.split('\t')
        if len(parts) < 2: continue
        if model.predict(get_vec(parts[0])) > model.predict(get_vec(parts[1])):
            correct += 1
        total += 1
    new_acc = (correct/total) * 100
    print(f"  Accuracy: {new_acc:.2f}%")

    print(f"\nChallenge Increase: {orig_acc - new_acc:.2f}% drop in model accuracy.")
    if new_acc < orig_acc:
        print("Conclusion: The new ruins ARE more challenging for the Part 1 hybrid model.")
    else:
        print("Conclusion: The new ruins are similar in difficulty.")

if __name__ == "__main__":
    main()
