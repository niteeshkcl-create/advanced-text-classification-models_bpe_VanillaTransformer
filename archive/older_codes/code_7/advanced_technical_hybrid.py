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
    'test_path': 'challenge-data/test.rand.txt',
    'bow_vocab_size': 5000,
    'ngram_n': 9,
    'lr': 0.1,
    'epochs': 1,
    'batch_size': 1024,
    'k': 0.1,
    'output_file': 'part1.txt'
}

# ============================================================
# 1. SYNTACTIC PILLAR: LAPLACE N-GRAMS + SKIP-GRAMS
# ============================================================
class AdvancedSyntacticPillar:
    def __init__(self, n, k=0.1):
        self.n = n
        self.k = k
        self.ngram_counts = defaultdict(Counter)
        self.ngram_totals = Counter()
        self.skipgram_counts = defaultdict(Counter)
        self.skipgram_totals = Counter()
        self.vocab = set()

    def train(self, sentences):
        print(f"  Training Advanced Syntactic Pillar (N={self.n}, Skip=1)...")
        for s in sentences:
            self.vocab.update(s)
            # Standard N-Grams
            padded = " " * (self.n - 1) + s + " "
            for i in range(len(padded) - self.n + 1):
                ctx = padded[i:i+self.n-1]
                char = padded[i+self.n-1]
                self.ngram_counts[ctx][char] += 1
                self.ngram_totals[ctx] += 1
            
            # 1-Skip-Bigrams (c1, skip, c2)
            padded_skip = "  " + s + "  "
            for i in range(len(padded_skip) - 2):
                c1 = padded_skip[i]
                c2 = padded_skip[i+2]
                self.skipgram_counts[c1][c2] += 1
                self.skipgram_totals[c1] += 1
        print(f"  Syntactic Pillar ready. Vocab: {len(self.vocab)}")

    def get_ngram_score(self, text):
        padded = " " * (self.n - 1) + text + " "
        log_p = 0
        v_size = len(self.vocab) + 1
        N = len(padded) - self.n + 1
        kv = self.k * v_size
        for i in range(N):
            ctx = padded[i:i+self.n-1]
            char = padded[i+self.n-1]
            prob = (self.ngram_counts[ctx][char] + self.k) / (self.ngram_totals[ctx] + kv)
            log_p += math.log(prob)
        return log_p / N if N > 0 else -10.0

    def get_skipgram_score(self, text):
        padded = "  " + text + "  "
        log_p = 0
        v_size = len(self.vocab) + 1
        N = len(padded) - 2
        kv = self.k * v_size
        for i in range(N):
            c1 = padded[i]
            c2 = padded[i+2]
            prob = (self.skipgram_counts[c1][c2] + self.k) / (self.skipgram_totals[c1] + kv)
            log_p += math.log(prob)
        return log_p / N if N > 0 else -10.0

# ============================================================
# 2. SEMANTIC PILLAR: BoW (COUNTS)
# ============================================================
class BOWVectorizer:
    def __init__(self, max_features=5000):
        self.max_features = max_features
        self.vocab = {}
        self.punctuation = set(string.punctuation)

    def _tokenize(self, text):
        return [t.strip(string.punctuation).lower() for t in text.split() if t.strip(string.punctuation)]

    def fit(self, sentences):
        print(f"  Fitting BoW ({self.max_features} words)...")
        counts = Counter()
        for s in sentences:
            counts.update(self._tokenize(s))
        top_words = [w for w, _ in counts.most_common(self.max_features)]
        self.vocab = {w: i for i, w in enumerate(top_words)}
        print(f"  BoW Fit complete.")

    def transform(self, text):
        vec = np.zeros(self.max_features, dtype=np.float32)
        tokens = self._tokenize(text)
        for t in tokens:
            if t in self.vocab:
                vec[self.vocab[t]] += 1.0
        return vec

# ============================================================
# 3. STRUCTURAL PILLAR: FUZZY VOCABULARY MATCH
# ============================================================
class FuzzyStructuralPillar:
    def __init__(self, vocab_set):
        self.vocab = vocab_set # Set of top strings
        self.alphabet = string.ascii_lowercase + string.digits + " '"

    def get_features(self, text):
        tokens = [t.strip(string.punctuation).lower() for t in text.split() if t.strip(string.punctuation)]
        if not tokens: return [0.0, 0.0]
        
        valid_count = 0
        fuzzy_count = 0
        
        for t in tokens:
            if t in self.vocab:
                valid_count += 1
            else:
                # Optimized typo check: only 1 char edit
                # Substitution only check for speed (common keyboard ruin pattern)
                found = False
                if len(t) < 15: # Skip very long ruins
                    for i in range(len(t)):
                        orig_char = t[i]
                        for c in "aeiouy rstln": # Check high-prob common replacements
                            if c == orig_char: continue
                            candidate = t[:i] + c + t[i+1:]
                            if candidate in self.vocab:
                                found = True; break
                        if found: break
                if found: fuzzy_count += 1
        
        integrity_ratio = valid_count / len(tokens)
        fuzzy_ratio = fuzzy_count / len(tokens)
        return [integrity_ratio, fuzzy_ratio]

# ============================================================
# 4. LINGUISTIC HEURISTICS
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
# 5. LOGISTIC REGRESSION MANAGER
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

    def predict_prob(self, X):
        return self.sigmoid(np.dot(X, self.w) + self.b)

# ============================================================
# 6. MASTER EXECUTION
# ============================================================
def main():
    print("--- Advanced Technical Hybrid (Code 7: Skip-Gram + Fuzzy) ---")
    
    # 1. Loading
    print("Loading data...")
    with open(CONFIG['train_path'], 'r', encoding='utf-8', errors='replace') as f:
        train_lines = [l.strip() for l in f if l.strip()]
    with open(CONFIG['val_path'], 'r', encoding='utf-8', errors='replace') as f:
        val_lines = [l.strip() for l in f if l.strip()]
        
    train_nat = [l.split('\t')[0] for l in train_lines if '\t' in l]

    # 2. Training Pillars
    print("[1/4] Training Feature Pillars...")
    syntactic = AdvancedSyntacticPillar(n=CONFIG['ngram_n'], k=CONFIG['k'])
    syntactic.train(train_nat)
    
    bow = BOWVectorizer(max_features=CONFIG['bow_vocab_size'])
    bow.fit(train_nat)
    
    fuzzy = FuzzyStructuralPillar(set(bow.vocab.keys()))

    # 3. Parameter Scaling
    print("[2/4] Estimating Scaling Parameters...")
    sample_indices = random.sample(range(len(train_nat)), 5000)
    feats = []
    for i in sample_indices:
        t = train_nat[i]
        f_all = np.concatenate([
            bow.transform(t),
            [syntactic.get_ngram_score(t)],
            [syntactic.get_skipgram_score(t)],
            fuzzy.get_features(t),
            get_linguistic_features(t)
        ])
        feats.append(f_all)
    
    mat = np.array(feats)
    mu = np.mean(mat, axis=0)
    std = np.std(mat, axis=0) + 1e-9

    # 4. Training Manager
    print("[3/4] Hybrid Training (Manager)...")
    total_dims = CONFIG['bow_vocab_size'] + 1 + 1 + 2 + 10
    model = LogisticRegressionSGD(total_dims)
    
    indices = list(range(len(train_lines)))
    random.shuffle(indices)
    
    batch_X, batch_y = [], []
    steps = 0
    start_time = time.time()
    for idx in indices[:400000]: # Larger training subset for extra complexity
        line = train_lines[idx]
        parts = line.split('\t')
        if len(parts) < 2: continue
        
        # Nat
        f_nat = np.concatenate([bow.transform(parts[0]), [syntactic.get_ngram_score(parts[0])], [syntactic.get_skipgram_score(parts[0])], fuzzy.get_features(parts[0]), get_linguistic_features(parts[0])])
        batch_X.append((f_nat - mu)/std)
        batch_y.append(1.0)
        
        # Rui
        f_rui = np.concatenate([bow.transform(parts[1]), [syntactic.get_ngram_score(parts[1])], [syntactic.get_skipgram_score(parts[1])], fuzzy.get_features(parts[1]), get_linguistic_features(parts[1])])
        batch_X.append((f_rui - mu)/std)
        batch_y.append(0.0)
        
        if len(batch_X) >= CONFIG['batch_size']:
            loss = model.update(np.array(batch_X), np.array(batch_y), CONFIG['lr'])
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
        f_a = (np.concatenate([bow.transform(parts[0]), [syntactic.get_ngram_score(parts[0])], [syntactic.get_skipgram_score(parts[0])], fuzzy.get_features(parts[0]), get_linguistic_features(parts[0])]) - mu)/std
        f_b = (np.concatenate([bow.transform(parts[1]), [syntactic.get_ngram_score(parts[1])], [syntactic.get_skipgram_score(parts[1])], fuzzy.get_features(parts[1]), get_linguistic_features(parts[1])]) - mu)/std
        if model.predict_prob(f_a) > model.predict_prob(f_b): correct += 1
        total += 1
    
    acc = (correct / total) * 100
    print(f"\nFinal Code 7 Accuracy: {acc:.2f}%")

    # 6. Competition Output
    if os.path.exists(CONFIG['test_path']):
        print(f"Generating Competition Output: {CONFIG['output_file']}...")
        with open(CONFIG['test_path'], 'r', encoding='utf-8', errors='replace') as f:
            test_lines = [l.strip() for l in f if l.strip()]
        
        with open(CONFIG['output_file'], 'w') as f_out:
            for line in test_lines:
                parts = line.split('\t')
                if len(parts) < 2:
                    f_out.write('A\n')
                    continue
                f_a = (np.concatenate([bow.transform(parts[0]), [syntactic.get_ngram_score(parts[0])], [syntactic.get_skipgram_score(parts[0])], fuzzy.get_features(parts[0]), get_linguistic_features(parts[0])]) - mu)/std
                f_b = (np.concatenate([bow.transform(parts[1]), [syntactic.get_ngram_score(parts[1])], [syntactic.get_skipgram_score(parts[1])], fuzzy.get_features(parts[1]), get_linguistic_features(parts[1])]) - mu)/std
                f_out.write('A\n' if model.predict_prob(f_a) > model.predict_prob(f_b) else 'B\n')
        print("Done!")

if __name__ == "__main__":
    main()
