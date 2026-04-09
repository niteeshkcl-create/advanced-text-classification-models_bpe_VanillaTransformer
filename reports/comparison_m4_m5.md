# Comparative Analysis: Model 4 vs. Model 5

This report analyzes the performance delta between the **Standard Hybrid Model** (`code_4`) and the **Advanced Hybrid Model** (`code_5`) after implementing the requested architectural upgrades.

---

## 📊 Results Summary
Both models were trained and evaluated using the standardized, zero-bias physical split (`train_a.txt` / `train_val.txt`).

| Metric | Model 4 (Standard) | Model 5 (Advanced) | Delta |
| :--- | :---: | :---: | :---: |
| **Smoothing** | Laplace (Add-0.1) | Kneser-Ney (Interpolated) | - |
| **Pillar 1 Weight** | Raw BoW Counts | TF-IDF | - |
| **Accuracy (N=9)** | **89.36%** | **80.32%** | -9.04% |

---

## 🔍 Technical Analysis: Why the Regression?

### 1. The "Generative vs. Discriminative" Paradox
**Interpolated Kneser-Ney (KN)** is considered the gold standard for *generating* natural text because it is extremely good at estimating probability for unseen-but-valid sequences. However:
- **Model 4 (Laplace)**: Assigns extremely low (harsh) probabilities to "impossible" character sequences. In this task, corrupted text often contains nonsensical clusters (e.g., `x#j9`). Laplace's harsh penalty makes these "impossible" strings stand out to the Logistic Regression manager.
- **Model 5 (KN)**: "Smooths" these transitions by looking at continuation probabilities. It is mathematically "kinder" to rare sequences. For this project, being "kind" to gibberish reduces the discriminative gap between natural and modified text.

### 2. Semantic Sparsity in TF-IDF
While **TF-IDF** is superior for long-document classification, in this project:
- Sentences are short, meaning Term Frequency (TF) rarely exceeds 1 for most discriminative words.
- The 1.9M-sample IDF weights might be down-weighting crucial "sanity check" words that were actually helpful in their raw count form.

### 3. Feature Complexity vs. Training Scale
Model 5 introduced significantly more complexity in the feature extraction pipeline. Achieving the same 89%+ accuracy likely requires a longer training duration and a larger optimization batch than the previous epoch-1 baseline, as the weight space for TF-IDF features is more sensitive than raw counts.

---

## 💡 Recommendation
For the purpose of **discriminative naturalness detection** (A vs. B comparison), the **Model 4 architecture (Laplace + Raw BoW)** remains the superior choice due to its ability to create sharp, decisive probability gradients between English syntax and random corruption. 

**Model 5** serves as an excellent research benchmark for generative language modeling but is less effective as a rigid "detector."
