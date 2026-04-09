#!/usr/bin/env python
# coding: utf-8
import sys
import os
import math
import time
import random
import numpy as np
from collections import Counter, defaultdict

"""
=============================================================
Hybrid Model Stage 1: N-Gram Optimization (N=6, 7, 8)
=============================================================
Comparing different N values to select the best character-level
signal for the master hybrid model.
"""

def load_data(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]
    except:
        with open(file_path, 'r', encoding='latin-1') as f:
            return [line.strip() for line in f if line.strip()]

class CharNGramModel:
    def __init__(self, n, k=1):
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

    def get_log_prob(self, sentence):
        log_p = 0.0
        padded = ('<s>' * (self.n - 1)) + sentence + '</s>'
        v_size = len(self.vocab)
        for i in range(len(padded) - self.n + 1):
            ctx = padded[i : i+self.n-1]
            char = padded[i+self.n-1]
            prob = (self.ngram_counts[ctx][char] + self.k) / (self.context_counts[ctx] + self.k * v_size)
            log_p += math.log(prob)
        return log_p

def evaluate_n(n, train_sentences, val_pairs):
    model = CharNGramModel(n)
    model.train(train_sentences)
    
    correct = 0
    total_log_p = 0
    total_chars = 0
    
    for line in val_pairs:
        parts = line.split('\t')
        s_nat, s_rui = parts[0], parts[1]
        
        lp_nat = model.get_log_prob(s_nat)
        lp_rui = model.get_log_prob(s_rui)
        
        if lp_nat > lp_rui:
            correct += 1
        
        total_log_p += lp_nat
        total_chars += (len(s_nat) + 1)
        
    acc = correct / len(val_pairs)
    perp = math.exp(-total_log_p / total_chars)
    return acc, perp

def main():
    train_path = '../challenge-data/train.txt'
    lines = load_data(train_path)
    split_idx = int(len(lines) * 0.95)
    train_lines = lines[:split_idx]
    val_lines = lines[split_idx:split_idx+5000] # Use subset for speed evaluation
    
    train_nat = [l.split('\t')[0] for l in train_lines if '\t' in l]
    
    print(f"{'N':>2} | {'Accuracy':>10} | {'Perplexity':>10}")
    print("-" * 30)
    for n in [6, 7, 8, 9, 10]:
        acc, perp = evaluate_n(n, train_nat, val_lines)
        print(f"{n:>2} | {acc:>10.4f} | {perp:>10.4f}")

if __name__ == "__main__":
    main()
