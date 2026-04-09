#!/usr/bin/env python3
import sys
import os
import random
import numpy as np

# Add code_9 to path to import components
sys.path.append(os.path.abspath("code_9"))
from hybrid_model import CharNGramModel, BOWVectorizer, LogisticRegressionSGD, get_linguistic_features, load_text

def run_experiment(vocab_size, train_lines, val_lines):
    print(f"\n>>> Testing BoW Vocab Size: {vocab_size}")
    
    # Configuration matches hybrid_model.py except for vocab_size
    CONFIG = {
        'ngram_n': 9,
        'ngram_k': 0.1,
        'lr': 0.1,
        'batch_size': 1024,
    }
    
    ngram = CharNGramModel(n=CONFIG['ngram_n'])
    bow = BOWVectorizer(max_features=vocab_size)
    total_dims = vocab_size + 1 + 10
    model = LogisticRegressionSGD(total_dims)
    
    train_nat = [l.split('\t')[0] for l in train_lines if '\t' in l]
    ngram.train(train_nat)
    bow.fit(train_nat)
    
    # Scaling parameters (using sample)
    sample_indices = random.sample(range(len(train_nat)), 10000)
    sample_feats = []
    for i in sample_indices:
        text = train_nat[i]
        f = np.concatenate([bow.transform_single(text), [ngram.get_log_prob_score(text)], get_linguistic_features(text)])
        sample_feats.append(f)
    mat = np.array(sample_feats)
    means = np.mean(mat, axis=0)
    stds = np.std(mat, axis=0) + 1e-9

    # Train LR (1 epoch)
    indices = list(range(len(train_lines)))
    random.shuffle(indices)
    batch_X, batch_y = [], []
    for step, idx in enumerate(indices):
        parts = train_lines[idx].split('\t')
        if len(parts) < 2: continue
        batch_X.append((np.concatenate([bow.transform_single(parts[0]), [ngram.get_log_prob_score(parts[0])], get_linguistic_features(parts[0])]) - means) / stds)
        batch_y.append(1.0)
        batch_X.append((np.concatenate([bow.transform_single(parts[1]), [ngram.get_log_prob_score(parts[1])], get_linguistic_features(parts[1])]) - means) / stds)
        batch_y.append(0.0)
        if len(batch_X) >= CONFIG['batch_size']:
            model.update(np.array(batch_X), np.array(batch_y), CONFIG['lr'])
            batch_X, batch_y = [], []
            if step % 100000 == 0:
                print(f"  Step {step}/{len(train_lines)}...", end="\r")

    # Evaluation
    correct = 0
    total = 0
    eval_subset = val_lines[:10000] # 10k for faster sweep
    for line in eval_subset:
        parts = line.split('\t')
        if len(parts) < 2: continue
        f_a = (np.concatenate([bow.transform_single(parts[0]), [ngram.get_log_prob_score(parts[0])], get_linguistic_features(parts[0])]) - means) / stds
        f_b = (np.concatenate([bow.transform_single(parts[1]), [ngram.get_log_prob_score(parts[1])], get_linguistic_features(parts[1])]) - means) / stds
        if model.predict(f_a) > model.predict(f_b): correct += 1
        total += 1
    
    acc = (correct/total) * 100
    print(f"\n  Final Accuracy for {vocab_size}: {acc:.2f}%")
    return acc

def main():
    train_path = 'challenge-data/train.txt'
    lines = load_text(train_path)
    random.seed(42)
    random.shuffle(lines)
    
    val_split = 0.1
    split_idx = int(len(lines) * (1 - val_split))
    train_lines = lines[:split_idx]
    val_lines = lines[split_idx:]
    
    vocab_sizes = [500, 600, 700, 800, 900, 1000]
    results = {}
    
    print(f"Starting sweep across {vocab_sizes}...")
    for size in vocab_sizes:
        acc = run_experiment(size, train_lines, val_lines)
        results[size] = acc
    
    print("\n" + "="*30)
    print("SWEEP RESULTS SUMMARY")
    print("="*30)
    print(f"{'Vocab Size':<12} | {'Accuracy':<10}")
    print("-" * 25)
    for size in vocab_sizes:
        print(f"{size:<12} | {results[size]:.2f}%")
    
    # Simple recommendation
    best_size = max(results, key=results.get)
    print(f"\nBest performing size: {best_size} with {results[best_size]:.2f}% accuracy.")

if __name__ == "__main__":
    main()
