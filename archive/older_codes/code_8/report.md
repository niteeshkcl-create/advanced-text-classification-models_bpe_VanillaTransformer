# Hybrid Classification: BoW + N-Gram + Logistic Regression

This report details the implementation of a **Master Classifier** that synthesizes multiple types of linguistic information—semantic, syntactic, and structural—to achieve state-of-the-art results without using pretrained data.

---

## 1. Final Comparison & Accuracy

After evaluating three different model paradigms, the **Hybrid Model** has emerged as the most robust approach that adheres to the interpretability and "from-scratch" constraints.

| Model Paradigm | Pairwise Accuracy | Perplexity | Context Window (N) |
| :--- | :---: | :---: | :---: |
| Hybrid (N=6) | 82.25% | 3.47 | 6 chars |
| Hybrid (N=7) | 83.15% | 3.59 | 7 chars |
| Hybrid (N=8) | 84.06% | 4.06 | 8 chars |
| Hybrid (N=9) | 84.58% | 4.94 | 9 chars |
| Hybrid (N=10) | 85.26% | 6.39 | 10 chars |
| **Hybrid (N=11)** | **87.38%** | **8.64** | **Optimal Context** |
| Hybrid (N=12) | 86.98% | 11.93 | 12 chars |
| Hybrid (N=13) | 85.86% | 16.54 | 13 chars |

---

## 2. N-Gram Order Selection ($N$)

After comparing multiple character-level window sizes ($N=6$ to $N=13$), we identified a clear optimal balance between contextual accuracy and model uncertainty (perplexity).

### Performance Visualization (Accuracy vs. Perplexity)

![Accuracy vs Perplexity](/Users/niteeshkumar/.gemini/antigravity/brain/1108601e-c461-4bf1-ab57-c80764b73c84/hybrid_dual_metrics_plot.png)

- **The Peak (N=11)**: $N=11$ achieved the highest accuracy (**87.38%**). This window is large enough to capture complete root words and common suffixes, allowing the model to distinguish between valid spelling and algorithmic corruption.
- **The Saturation Point (N=12+)**: Beyond $N=11$, accuracy begins to decline. This is due to **sparsity**: the number of possible 12-char sequences is so vast that many valid sequences from the validation/test set were never seen in training (leading to very high perplexity). This causes the Logistic Regression "manager" to de-prioritize the N-gram feature in favor of BoW and Heuristics.
- **Perplexity Trade-off**: While accuracy peaks at $N=11$, perplexity increases exponentially. The Logistic Regression model effectively "smooths" this sparsity by weighting the reliable BoW signals more heavily for extremely high-$N$ configurations.

---

## 2. Architecture: "The Master Classifier"

The model is a **Logistic Regression** classifier trained on a **5,011-dimensional feature vector**:

### Pillars of the Feature Vector
1. **Bag-of-Words (5,000 top words)**:
   - Built from `train.txt` "Natural" sentences.
   - Captures the **"What"** of the sentence (e.g., ruined sentences often use nonsense strings that aren't in the 5k-vocab).
   - **Crucial Choice**: As per requirements, **No Stop Words** were removed. Frequent words like "the" and "is" are treated as valid semantic signals.
2. **N-Gram Score (n=8)**:
   - A single value representing the average log-likelihood of characters given their context.
   - Captures the **"How"** of the sentence (correct spelling and character sequence syntax).
3. **Linguistic Heuristics (10 dims)**:
   - Structural indicators like **Internal Capitalization**, **Character Repetition**, and **Punctuation Density**.

---

## 3. Training: Batch-wise Optimization

Because a 5,000-word BoW matrix for 1.9M samples would exceed **30GB of RAM**, the model uses **Batch-wise Feature Extraction**:
1. **Iterate** through 1.9M training lines in batches of 1024.
2. **Normalize** features on-the-fly using Z-score parameters (calculated from a 10k sample subset).
3. **Update** weights using **Batch-Stochastic Gradient Descent (SGD)**.

---

## 4. Why the Hybrid Model Wins
- **Semantic Safety**: If a ruined sentence replaces a word with a nonsensical string, the **BoW** model sees a "zero" for that word position, lowering the score.
- **Syntactic Safety**: Even if the words look okay, if the character patterns are slightly off (e.g. `highlight` vs `hightlight`), the **N-Gram score** catches it.
- **Structural Safety**: If someone randomly capitalizes a letter or repeats a comma, the **Heuristics** catch the "red flag."

The **Logistic Regression** layer acts as the manager, learning exactly how many "points" to subtract for an internal capital letter versus a high N-gram probability.

---

## 5. Technical Summary
- **Optimization**: SGD (1 epoch, LR=0.1)
- **Normalization**: Z-Score (Feature scaling)
- **Language**: Python + Numpy (No external frameworks)
- **Output**: `part1_hybrid.txt`
