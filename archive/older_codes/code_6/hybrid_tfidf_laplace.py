import sys
import os
import math
import time
import random
import string
import numpy as np
from collections import Counter, defaultdict

# Configuration
CONFIG = {
    'train_path': 'train_a.txt',
    'val_path': 'train_val.txt',
    'bow_vocab_size': 5000,
    'ngram_n': 9, # Consistent with Model 4 peak
    'lr': 0.1,
    'epochs': 1,
    'batch_size': 1024,
    'k': 0.1 # Laplace Smoothing Constant
}

# ============================================================
# 1. SYNTACTIC PILLAR: LAPLACE (ADD-K) N-GRAM (Code 4 Logic)
# ============================================================
class LaplaceNGramModel:
    def __init__(self, n, k=0.1):
        self.n = n
        self.k = k
        self.counts = defaultdict(Counter)
        self.ctx_totals = Counter()
        self.vocab = set()

    def train(self, sentences):
        print(f"  Training Laplace N-Gram (N={self.n}, k={self.k})...")
        for s in sentences:
            self.vocab.update(s)
            padded = " " * (self.n - 1) + s + " "
            for i in range(len(padded) - self.n + 1):
                ctx = padded[i:i+self.n-1]
                char = padded[i+self.n-1]
                self.counts[ctx][char] += 1
                self.ctx_totals[ctx] += 1
        print(f"  Laplace Training complete. Vocab: {len(self.vocab)}")

    def get_score(self, text):
        padded = " " * (self.n - 1) + text + " "
        log_prob = 0
        v_size = len(self.vocab) + 1 # +1 for unknown/space
        N = len(padded) - self.n + 1
        kv = self.k * v_size
        
        for i in range(N):
            ctx = padded[i : i+self.n-1]
            char = padded[i+self.n-1]
            prob = (self.counts[ctx][char] + self.k) / (self.ctx_totals[ctx] + kv)
            log_prob += math.log(prob)
        return log_prob / N if N > 0 else -10.0

# ============================================================
# 2. SEMANTIC PILLAR: TF-IDF VECTORIZER (Code 5 Logic)
# ============================================================
class TFIDFVectorizer:
    def __init__(self, max_features=5000):
        self.max_features = max_features
        self.vocab = {}
        self.idf = None

    def _tokenize(self, text):
        return [t.strip(string.punctuation).lower() for t in text.split() if t.strip(string.punctuation)]

    def fit(self, sentences):
        print(f"  Fitting TF-IDF ({self.max_features} words)...")
        word_doc_freq = Counter()
        for s in sentences:
            tokens = set(self._tokenize(s))
            for t in tokens:
                word_doc_freq[t] += 1
        
        top_words = [w for w, _ in word_doc_freq.most_common(self.max_features)]
        self.vocab = {w: i for i, w in enumerate(top_words)}
        
        num_docs = len(sentences)
        self.idf = np.zeros(self.max_features)
        for w, i in self.vocab.items():
            self.idf[i] = math.log(num_docs / (1 + word_doc_freq[w]))
        print(f"  TF-IDF Fit complete.")

    def transform(self, text):
        vec = np.zeros(self.max_features)
        tokens = self._tokenize(text)
        counts = Counter(tokens)
        for t, count in counts.items():
            if t in self.vocab:
                idx = self.vocab[t]
                vec[idx] = count * self.idf[idx]
        return vec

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
# 4. LOGISTIC REGRESSION MANAGER
# ============================================================
class LogisticRegressionSGD:
    def __init__(self, d):
        self.w = np.zeros(d)
        self.b = 0.0

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -100, 100)))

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

# ============================================================
# 5. MASTER EXECUTION
# ============================================================
def main():
    print("--- Laplace + TF-IDF Hybrid Model (Code 6) ---")
    
    # 1. Load splits
    print("Loading datasets...")
    with open(CONFIG['train_path'], 'r') as f:
        train_lines = [l.strip() for l in f if l.strip()]
    with open(CONFIG['val_path'], 'r') as f:
        val_lines = [l.strip() for l in f if l.strip()]

    train_nat = [l.split('\t')[0] for l in train_lines if '\t' in l]

    # 2. Train Internal Models
    print("[1/4] Training Laplace and TF-IDF...")
    ngram = LaplaceNGramModel(n=CONFIG['ngram_n'], k=CONFIG['k'])
    ngram.train(train_nat)
    
    tfidf = TFIDFVectorizer(max_features=CONFIG['bow_vocab_size'])
    tfidf.fit(train_nat)

    # 3. Scaling
    print("[2/4] Estimating Scaling Parameters...")
    sample_indices = random.sample(range(len(train_nat)), 5000)
    feats = []
    for i in sample_indices:
        t = train_nat[i]
        f_vec = np.concatenate([tfidf.transform(t), [ngram.get_score(t)], get_linguistic_features(t)])
        feats.append(f_vec)
    
    mat = np.array(feats)
    mu = np.mean(mat, axis=0)
    std = np.std(mat, axis=0) + 1e-9

    # 4. Hybrid Training
    print("[3/4] Hybrid Training...")
    dims = CONFIG['bow_vocab_size'] + 1 + 10
    lr_model = LogisticRegressionSGD(dims)
    
    batch_X, batch_y = [], []
    steps = 0
    indices = list(range(len(train_lines)))
    random.shuffle(indices)
    
    start_time = time.time()
    for idx in indices[:200000]: # Training on subset for speed parity with code_5 test
        parts = train_lines[idx].split('\t')
        if len(parts) < 2: continue
        
        f_nat = np.concatenate([tfidf.transform(parts[0]), [ngram.get_score(parts[0])], get_linguistic_features(parts[0])])
        batch_X.append((f_nat - mu)/std)
        batch_y.append(1.0)
        
        f_rui = np.concatenate([tfidf.transform(parts[1]), [ngram.get_score(parts[1])], get_linguistic_features(parts[1])])
        batch_X.append((f_rui - mu)/std)
        batch_y.append(0.0)
        
        if len(batch_X) >= CONFIG['batch_size']:
            loss = lr_model.update(np.array(batch_X), np.array(batch_y), CONFIG['lr'])
            steps += 1
            batch_X, batch_y = [], []
            if steps % 50 == 0:
                print(f"  Step {steps} | Loss: {loss:.4f} | Time: {time.time()-start_time:.1f}s")

    # 5. Validation
    print("[4/4] Validating on train_val.txt...")
    correct = 0
    total = 0
    for line in val_lines[:5000]:
        parts = line.split('\t')
        if len(parts) < 2: continue
        f_a = (np.concatenate([tfidf.transform(parts[0]), [ngram.get_score(parts[0])], get_linguistic_features(parts[0])]) - mu)/std
        f_b = (np.concatenate([tfidf.transform(parts[1]), [ngram.get_score(parts[1])], get_linguistic_features(parts[1])]) - mu)/std
        if lr_model.predict(f_a) > lr_model.predict(f_b): correct += 1
        total += 1
    
    acc = (correct / total) * 100
    print(f"\nFinal Code 6 Accuracy: {acc:.2f}%")

    with open('report_code6.md', 'w') as f:
        f.write("# Project Alpha: Phase 7 Report (Code 6)\n\n")
        f.write("## Configuration\n")
        f.write("- **Syntax**: Laplace (Add-0.1) - The 'Harsh' Detector.\n")
        f.write("- **Semantics**: TF-IDF Weighting - The 'Inference' Manager.\n\n")
        f.write("## Results\n")
        f.write(f"- **Accuracy on Stage Validation**: **{acc:.2f}%**\n")
        f.write("- **Comparison vs Code 4 (Raw BoW)**: 89.36%\n")
        f.write("- **Comparison vs Code 5 (KN + TF-IDF)**: 80.32%\n")

if __name__ == "__main__":
    main()
