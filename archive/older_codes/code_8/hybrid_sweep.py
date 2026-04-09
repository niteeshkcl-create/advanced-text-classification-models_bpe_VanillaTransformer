import os
import sys
import math
import random
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

CONFIG = {
    'train_path': '../challenge-data/train.txt',
    'val_split':  0.05,
    'bow_vocab_size': 5000,
    'lr': 0.1,
    'epochs': 1,
    'batch_size': 2048, # Larger batch for speed during sweep
}

# ============================================================
# UTILITIES & REUSED CLASSES (Simplified from hybrid_model.py)
# ============================================================

def load_text(path):
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        return [line.strip() for line in f if line.strip()]

def get_linguistic_features(s):
    # 1. Internal capitalization
    words = s.split()
    internal_caps = 0
    for w in words:
        if len(w) > 1 and any(c.isupper() for c in w[1:]):
            internal_caps += 1
    
    # 2. Punctuation density
    punct_chars = set(".,!?;:()\"'-")
    p_count = sum(1 for c in s if c in punct_chars)
    p_density = p_count / len(s) if len(s) > 0 else 0
    
    # 3. Whitespace ratio
    w_count = sum(1 for c in s if c.isspace())
    w_ratio = w_count / len(s) if len(s) > 0 else 0
    
    # 4. Avg word length
    avg_w_len = len(s) / len(words) if len(words) > 0 else 0
    
    # 5. Char repetition index
    rep = 0
    for i in range(len(s)-1):
        if s[i] == s[i+1]: rep += 1
    rep_idx = rep / len(s) if len(s) > 0 else 0
    
    # 6. Digit density
    d_count = sum(1 for c in s if c.isdigit())
    d_density = d_count / len(s) if len(s) > 0 else 0
    
    # 7. Alpha ratio
    a_count = sum(1 for c in s if c.isalpha())
    a_ratio = a_count / len(s) if len(s) > 0 else 0
    
    # 8. Log length
    log_len = math.log(len(s) + 1)
    
    # 9. Cap ratio
    cap_count = sum(1 for c in s if c.isupper())
    cap_ratio = cap_count / len(s) if len(s) > 0 else 0
    
    # 10. Word count
    word_count = len(words)
    
    return [internal_caps, p_density, w_ratio, avg_w_len, rep_idx, d_density, a_ratio, log_len, cap_ratio, word_count]

class CharNGramModel:
    def __init__(self, n=8):
        self.n = n
        self.counts = {}
        self.context_counts = {}
        self.vocab = set()

    def train(self, sentences):
        for s in sentences:
            s_pad = "^" * (self.n - 1) + s + "$"
            for i in range(len(s_pad) - self.n + 1):
                ngram = s_pad[i:i+self.n]
                context = ngram[:-1]
                self.counts[ngram] = self.counts.get(ngram, 0) + 1
                self.context_counts[context] = self.context_counts.get(context, 0) + 1
                self.vocab.add(ngram[-1])

    def get_log_prob_score(self, s):
        s_pad = "^" * (self.n - 1) + s + "$"
        log_p = 0
        v_size = len(self.vocab)
        for i in range(len(s_pad) - self.n + 1):
            ngram = s_pad[i:i+self.n]
            context = ngram[:-1]
            c_count = self.counts.get(ngram, 0)
            ctx_count = self.context_counts.get(context, 0)
            # Laplace smoothing
            prob = (c_count + 0.1) / (ctx_count + 0.1 * v_size)
            log_p += math.log(prob)
        return log_p / (len(s) + 1)

class BOWVectorizer:
    def __init__(self, max_features=5000):
        self.max_features = max_features
        self.vocab = {}

    def fit(self, sentences):
        counts = {}
        for s in sentences:
            # Simple tokenization: lower + strip punct
            words = s.lower().replace('.', '').replace(',', '').replace('!', '').split()
            for w in words:
                counts[w] = counts.get(w, 0) + 1
        sorted_words = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        self.vocab = {word: i for i, (word, _) in enumerate(sorted_words[:self.max_features])}

    def transform_single(self, s):
        vec = np.zeros(self.max_features)
        words = s.lower().replace('.', '').replace(',', '').replace('!', '').split()
        for w in words:
            if w in self.vocab:
                vec[self.vocab[w]] += 1
        # L2 norm
        norm = np.linalg.norm(vec)
        if norm > 0: vec /= norm
        return vec

class LogisticRegressionSGD:
    def __init__(self, dim):
        self.w = np.zeros(dim)
        self.b = 0.0

    def update(self, X, y, lr):
        z = np.dot(X, self.w) + self.b
        exp_z = np.exp(np.clip(-z, -500, 500))
        y_hat = 1 / (1 + exp_z)
        error = y_hat - y
        grad_w = np.dot(X.T, error) / len(y)
        grad_b = np.mean(error)
        self.w -= lr * grad_w
        self.b -= lr * grad_b
        return -np.mean(y * np.log(y_hat + 1e-9) + (1-y) * np.log(1-y_hat + 1e-9))

    def predict(self, x):
        z = np.dot(x, self.w) + self.b
        return 1 / (1 + np.exp(np.clip(-z, -500, 500)))

# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    print("--- Hybrid Model Sweep (N=11, 12, 13) ---")
    
    # 1. Load Data
    lines = load_text(CONFIG['train_path'])
    split_idx = int(len(lines) * (1 - CONFIG['val_split']))
    train_lines = lines[:split_idx]
    val_lines = lines[split_idx:]
    
    train_nat = [l.split('\t')[0] for l in train_lines if '\t' in l]
    
    # Pre-fit BoW (same for all N)
    print("Fitting BoW Vocabulary...")
    bow = BOWVectorizer(max_features=CONFIG['bow_vocab_size'])
    bow.fit(train_nat)
    
    # Results data based on previous runs + new runs
    n_results = {
        6: 82.25, # Ref data from previous
        8: 84.06,
        9: 84.58,
        10: 85.26
    }
    
    for n_val in [11, 12, 13]:
        print(f"\nEvaluating N={n_val}...")
        
        # Train N-gram
        ngram = CharNGramModel(n=n_val)
        ngram.train(train_nat)
        
        # Scaling
        sample_indices = random.sample(range(len(train_nat)), 10000)
        sample_feats = []
        for i in sample_indices:
            text = train_nat[i]
            sample_feats.append(np.concatenate([bow.transform_single(text), [ngram.get_log_prob_score(text)], get_linguistic_features(text)]))
        mat = np.array(sample_feats)
        means = np.mean(mat, axis=0)
        stds  = np.std(mat, axis=0) + 1e-9
        
        # Training
        total_dims = CONFIG['bow_vocab_size'] + 1 + 10
        model = LogisticRegressionSGD(total_dims)
        indices = list(range(len(train_lines)))
        random.shuffle(indices)
        
        # Single Epoch
        batch_X, batch_y = [], []
        for step, idx in enumerate(indices):
            parts = train_lines[idx].split('\t')
            if len(parts) < 2: continue
            
            # Pair training
            f_nat = np.concatenate([bow.transform_single(parts[0]), [ngram.get_log_prob_score(parts[0])], get_linguistic_features(parts[0])])
            batch_X.append((f_nat - means) / stds)
            batch_y.append(1.0)
            
            f_rui = np.concatenate([bow.transform_single(parts[1]), [ngram.get_log_prob_score(parts[1])], get_linguistic_features(parts[1])])
            batch_X.append((f_rui - means) / stds)
            batch_y.append(0.0)
            
            if len(batch_X) >= CONFIG['batch_size']:
                model.update(np.array(batch_X), np.array(batch_y), CONFIG['lr'])
                batch_X, batch_y = [], []
                if (step // (CONFIG['batch_size']//2)) % 250 == 0:
                    sys.stdout.write('.')
                    sys.stdout.flush()
        
        # Validation
        correct = 0
        v_subset = val_lines[:5000]
        for line in v_subset:
            parts = line.split('\t')
            if len(parts) < 2: continue
            f_a = (np.concatenate([bow.transform_single(parts[0]), [ngram.get_log_prob_score(parts[0])], get_linguistic_features(parts[0])]) - means) / stds
            f_b = (np.concatenate([bow.transform_single(parts[1]), [ngram.get_log_prob_score(parts[1])], get_linguistic_features(parts[1])]) - means) / stds
            if model.predict(f_a) > model.predict(f_b): correct += 1
        
        acc = (correct / len(v_subset)) * 100
        n_results[n_val] = acc
        print(f"\nN={n_val} Accuracy: {acc:.2f}%")

    # Final Plotting
    print("\nGenerating plot...")
    sorted_n = sorted(n_results.items())
    x_vals = [x for x, y in sorted_n]
    y_vals = [y for x, y in sorted_n]
    
    plt.figure(figsize=(10, 6))
    plt.plot(x_vals, y_vals, marker='o', linestyle='-', color='b', linewidth=2, markersize=8)
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.title('Hybrid Model Accuracy vs N-gram Order (N)', fontsize=14)
    plt.xlabel('N-gram Order (N)', fontsize=12)
    plt.ylabel('Validation Accuracy (%)', fontsize=12)
    plt.xticks(x_vals)
    for x, y in zip(x_vals, y_vals):
        plt.text(x, y + 0.05, f"{y:.2f}%", ha='center', fontsize=10)
    
    plt.savefig('hybrid_accuracy_plot.png')
    print("Plot saved as 'hybrid_accuracy_plot.png'")
    
    print("\n--- Summary ---")
    for n, acc in sorted_n:
        print(f"N={n}: {acc:.2f}%")

if __name__ == "__main__":
    main()
