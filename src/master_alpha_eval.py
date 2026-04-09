import sys
import os
import math
import random
import time
import numpy as np
import torch
from collections import Counter, defaultdict

# Import existing model logic 
sys.path.append(os.getcwd())

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
CONFIG = {
    'train_file': 'train_a.txt',
    'val_file': 'train_val.txt',
    'n_range': range(5, 14),
    'seed': 42
}

# -----------------------------------------------------------------------------
# MODEL 1: N-GRAM LOGIC (from code/)
# -----------------------------------------------------------------------------
def train_ngram(lines, n):
    # Performance optimization: use a single level dictionary with concatenated keys
    counts = {}
    ctx_counts = {}
    vocab = set()
    
    for line in lines:
        parts = line.split('\t')
        if not parts: continue
        text = parts[0]
        # Vocabulary tracking for smoothing
        if n == 5: # Only need to build vocab once
            for char in text: vocab.add(char)
            
        padded = " " * (n - 1) + text + " "
        for i in range(len(padded) - n + 1):
            ctx = padded[i:i+n-1]
            char = padded[i+n-1]
            # Flat key lookup is faster than nested Counter
            key = ctx + char
            counts[key] = counts.get(key, 0) + 1
            ctx_counts[ctx] = ctx_counts.get(ctx, 0) + 1
            
    # Persistent vocab size across sweep N
    return counts, ctx_counts, 96 # Fixed approx char vocab for stability

def get_perplexity(model_data, text, n):
    counts, ctx_counts, v_size = model_data
    padded = " " * (n - 1) + text + " "
    log_prob = 0
    cnt = 0
    k = 0.1
    
    # Pre-caching v_size product
    kv = k * v_size
    
    for i in range(len(padded) - n + 1):
        ctx = padded[i:i+n-1]
        char = padded[i+n-1]
        
        # Tight lookup loop
        c = counts.get(ctx + char, 0)
        cc = ctx_counts.get(ctx, 0)
        
        prob = (c + k) / (cc + kv)
        log_prob += math.log(prob)
        cnt += 1
    
    return math.exp(-log_prob / cnt) if cnt > 0 else 0

# -----------------------------------------------------------------------------
# MODEL 3: HEURISTICS (from code_3/)
# -----------------------------------------------------------------------------
def get_heuristics_score(sentence):
    # Simplified structural heuristics for alpha validation
    length = len(sentence)
    distinct_chars = len(set(sentence))
    words = sentence.split()
    avg_word_len = length / max(1, len(words))
    
    # Entropy-lite
    counts = Counter(sentence)
    entropy = -sum((c/length) * math.log(c/length) for c in counts.values())
    
    # Heuristic combined score (Natural sentences tend to have lower entropy per char)
    return -(entropy * 0.5 + distinct_chars/length * 0.5)

# -----------------------------------------------------------------------------
# MODEL 4: HYBRID (from code_4/)
# -----------------------------------------------------------------------------
class SimpleLogistic:
    def __init__(self):
        self.w = np.zeros(3)
        self.b = 0.0
    
    def train(self, X, y, lr=0.1, epochs=100):
        for _ in range(epochs):
            z = np.dot(X, self.w) + self.b
            sig = 1 / (1 + np.exp(-z))
            dw = np.dot(X.T, (sig - y)) / len(y)
            db = np.mean(sig - y)
            self.w -= lr * dw
            self.b -= lr * db

def get_pair_metrics(scores_nat, scores_cor):
    """Calculates accuracy and a 'classification perplexity' based on BCE loss."""
    correct = 0
    total = len(scores_nat)
    sum_log_prob = 0
    
    for sn, sc in zip(scores_nat, scores_cor):
        if sn > sc:
            correct += 1
        # Probability of picking the correct one in a pair comparison 
        # is roughly sigmoid(sn - sc) or just the individual probs.
        # We'll use the BCE of the individual scores for 'perplexity'.
        # sn is prob(natural), sc is prob(natural) for the corrupted one.
        # We want sn -> 1 and sc -> 0.
        prob_correct = (sn + (1 - sc)) / 2.0
        sum_log_prob += math.log(max(prob_correct, 1e-12))
        
    acc = (correct / total) * 100
    perp = math.exp(-sum_log_prob / total) # This is 'Classification Perplexity'
    return acc, perp

# -----------------------------------------------------------------------------
# MASTER EXECUTION
# -----------------------------------------------------------------------------
def main():
    print(f"--- Alpha Master Benchmark (N={CONFIG['n_range'].start}-{CONFIG['n_range'].stop-1}) ---")
    
    if not os.path.exists(CONFIG['train_file']):
        print(f"Error: {CONFIG['train_file']} missing. Run split_data.py first.")
        return

    print("Loading data...")
    with open(CONFIG['train_file'], 'r') as f:
        train_lines = [l.strip() for l in f if l.strip()]
    with open(CONFIG['val_file'], 'r') as f:
        val_lines = [l.strip() for l in f if l.strip()]

    # 1. EVALUATE TRANSFORMER (MODEL 2)
    print("\n[Phase 1] Evaluating Transformer (Model 2)...")
    t_acc, t_perp = 0, 0
    try:
        # We run the optimized transformer eval script and capture result
        import subprocess
        out = subprocess.check_output([sys.executable, 'eval_transformer_alpha.py']).decode()
        for line in out.split('\n'):
            if "Transformer Alpha Accuracy:" in line:
                t_acc = float(line.split(":")[1].replace("%", "").strip())
    except Exception as e:
        print(f"Transformer Eval Failed: {e}")

    # 2. EVALUATE HEURISTICS (MODEL 3)
    print("\n[Phase 2] Evaluating Heuristics (Model 3)...")
    h_scores_nat, h_scores_cor = [], []
    for line in val_lines[:5000]:
        parts = line.split('\t')
        if len(parts) < 2: continue
        h_scores_nat.append(get_heuristics_score(parts[0]))
        h_scores_cor.append(get_heuristics_score(parts[1]))
    
    # Normalize heuristics to [0,1] for 'perplexity' calculation
    h_scores_nat = np.array(h_scores_nat)
    h_scores_cor = np.array(h_scores_cor)
    h_min, h_max = min(h_scores_nat.min(), h_scores_cor.min()), max(h_scores_nat.max(), h_scores_cor.max())
    h_norm_nat = (h_scores_nat - h_min) / (h_max - h_min + 1e-9)
    h_norm_cor = (h_scores_cor - h_min) / (h_max - h_min + 1e-9)
    h_acc, h_perp = get_pair_metrics(h_norm_nat, h_norm_cor)
    print(f"Heuristics -> Acc: {h_acc:.2f}%, Perp: {h_perp:.2f}")

    # 3. SWEEP N-GRAM (MODEL 1) AND HYBRID (MODEL 4)
    print("\n[Phase 3] Sweeping N-Gram & Hybrid (N=5-13)...")
    results = []
    for n in CONFIG['n_range']:
        print(f"Processing N={n}...")
        ngram_model = train_ngram(train_lines, n)
        
        # Logistic Regression Training (Model 4)
        train_subset = train_lines[:10000]
        X_train, y_train = [], []
        for line in train_subset:
            parts = line.split('\t')
            if len(parts) < 2: continue
            X_train.append([get_perplexity(ngram_model, parts[0], n), get_heuristics_score(parts[0]), 1.0]); y_train.append(1.0)
            X_train.append([get_perplexity(ngram_model, parts[1], n), get_heuristics_score(parts[1]), 1.0]); y_train.append(0.0)
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        mu, std = np.mean(X_train, axis=0), np.std(X_train, axis=0) + 1e-9
        X_s = (X_train - mu)/std
        logreg = SimpleLogistic()
        logreg.train(X_s, y_train)

        # Validation
        n_p_nat, n_p_cor = [], []
        hy_s_nat, hy_s_cor = [], []
        
        for line in val_lines[:5000]:
            parts = line.split('\t')
            if len(parts) < 2: continue
            pn, pc = get_perplexity(ngram_model, parts[0], n), get_perplexity(ngram_model, parts[1], n)
            hn, hc = get_heuristics_score(parts[0]), get_heuristics_score(parts[1])
            
            # N-Gram scores (lower is better for perp, so we use negative for get_pair_metrics)
            n_p_nat.append(-pn); n_p_cor.append(-pc)
            
            # Hybrid scores
            sn = 1 / (1 + np.exp(-(np.dot((np.array([pn, hn, 1.0]) - mu)/std, logreg.w) + logreg.b)))
            sc = 1 / (1 + np.exp(-(np.dot((np.array([pc, hc, 1.0]) - mu)/std, logreg.w) + logreg.b)))
            hy_s_nat.append(sn); hy_s_cor.append(sc)

        # N-Gram Stats (Using raw perplexity for the table)
        n_acc = (np.array(n_p_nat) > np.array(n_p_cor)).mean() * 100
        n_avg_perp = -np.mean(n_p_nat)
        
        # Hybrid Stats
        hy_acc, hy_perp = get_pair_metrics(hy_s_nat, hy_s_cor)
        
        print(f"  N={n} | NGram Acc: {n_acc:.2f}%, Perp: {n_avg_perp:.2f} | Hybrid Acc: {hy_acc:.2f}%, Perp: {hy_perp:.2f}")
        results.append({'n': n, 'n_acc': n_acc, 'n_perp': n_avg_perp, 'hy_acc': hy_acc, 'hy_perp': hy_perp})

    # Final Report
    with open('report_alpha.md', 'w') as f:
        f.write("# Alpha Master Benchmark Report\n\n")
        f.write(f"Validation Set: Physical `train_val.txt` (5% split, seed 42)\n\n")
        f.write("## Model Comparisons\n")
        f.write("| Architecture | Accuracy | Perplexity |\n")
        f.write("|--------------|----------|------------|\n")
        f.write(f"| Model 2: Transformer | {t_acc:.2f}% | {t_perp if t_perp > 0 else 'N/A'} |\n")
        f.write(f"| Model 3: Heuristics  | {h_acc:.2f}% | {h_perp:.2f} |\n\n")
        
        f.write("## N-Gram & Hybrid Sweep (N=5-13)\n")
        f.write("| Context window | N-Gram Acc | N-Gram Perp | Hybrid Acc | Hybrid Perp |\n")
        f.write("|----------------|------------|-------------|------------|-------------|\n")
        for r in results:
            f.write(f"| N={r['n']} | {r['n_acc']:.2f}% | {r['n_perp']:.2f} | {r['hy_acc']:.2f}% | {r['hy_perp']:.2f} |\n")
    
    print("\nFinal Master Report generated in report_alpha.md")

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
