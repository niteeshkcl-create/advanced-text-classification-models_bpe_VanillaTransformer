# Technical Deep Dive: Hybrid Ensemble Model (Model 4)

The Hybrid Model represents the pinnacle of this project's evolutionary journey. By combining statistical frequency, local character sequences, and structural heuristics into a unified **Logistic Regression Manager**, it achieves superior naturalness detection on high-noise datasets.

---

## 🏗 High-Level Architecture
The model operates as a "trio of experts" weighted by a single linear classifier.

```mermaid
graph TD
    A[Raw Sentence Pair] --> B[Feature Extraction Pipeline]
    
    subgraph "The Three Pillars"
    B --> C["Semantic Pillar (BoW)"]
    B --> D["Syntactic Pillar (N-Gram)"]
    B --> E["Structural Pillar (Heuristics)"]
    end
    
    C --> F[5000-dim Count Vector]
    D --> G[1-dim Log-Likelihood Score]
    E --> H[10-dim Linguistic Heuristics]
    
    F & G & H --> I[Z-Score Scaling]
    I --> J["Logistic Regression Manager (W)"]
    J --> K[Prediction: Natural vs Corrupted]
```

---

## 1. The Semantic Pillar: Bag-of-Words (BoW)
**Purpose**: Detects "vocabulary ruins" where words are replaced by random tokens or non-English gibberish.

- **Vocabulary**: The top 5,000 most frequent tokens in `train.txt`.
- **Normalization**: Tokens are lowercased and stripped of leading/trailing punctuation (e.g., `Hello!` -> `hello`).
- **Feature Vector**: A count-based vector representing the presence and frequency of global English semantics.
- **Why it matters**: If a sentence contains words like "system", "the", or "nature", the BoW signal provides strong "Natural" evidence regardless of the character sequence.

---

## 2. The Syntactic Pillar: N-Gram Scoring
**Purpose**: Detects "spelling ruins" and "transition errors" (e.g., `H#llo` or `th3`).

- **Order**: $N=11$ (Selected via the Alpha Sweep as the optimal context window).
- **Math**: Calculates the average log-probability of characters given their context.
- **Smoothing**: uses **Laplace (Add-k) Smoothing** to handle data sparsity:
  $$P(c|ctx) = \frac{count(ctx, c) + k}{count(ctx) + k \cdot |V|}$$
- **Why it matters**: It catches unnatural character clusters that BoW might miss, especially in short sentences or words not in the top 5,000.

---

## 3. The Structural Pillar: Human Heuristics
**Purpose**: Detects "encoding/keyboard ruins" (e.g., `RaNdOm CaPs` or `!!!!!!!`).

The model extracts 10 specific structural "red flags":
1. **Internal Caps**: CamelCase or random caps inside words.
2. **Punctuation Density**: Ratio of symbols to total characters.
3. **Whitespace Ratio**: Detects missing or excessive spaces.
4. **Average Word Length**: Natural English averages ~5 chars; ruins are often much shorter.
5. **Char Repetition**: Repeated sequences (e.g., `aaaaaa`).
6. **Digit Density**: High digit-to-char ratios.
7. **Alpha Ratio**: Percentage of letters.
8. **Log Length**: Scale-invariant length signal.
9. **Cap Ratio**: Overall percentage of uppercase letters.
10. **Word Count**: Normalized density of words.

---

## 4. The Manager: Logistic Regression
The different scales of these features (counts vs. log-probs vs. ratios) are unified using **Z-Score Normalization** before entering the classifier:
$$X_{scaled} = \frac{X - \mu}{\sigma}$$

### Training Strategy
- **Optimizer**: Batch Stochastic Gradient Descent (SGD) implemented from scratch in Numpy.
- **Loss Function**: Binary Cross-Entropy (BCE).
- **Scale**: Trained on all 1,950,000 samples in a single pass (Epoch 1) to maximize generalization.

---

## 📈 Why the Hybrid Model Wins
| Model | Strength | Weakness | Hybrid Solution |
| :--- | :--- | :--- | :--- |
| **N-Gram** | Perfectly catches local spelling errors. | Weak against global syntax/semantics. | BoW fills the semantic gap. |
| **BoW** | Strong semantic verification. | Blind to internal word corruption (e.g., `helly`). | N-Gram catches character shifts. |
| **Heuristics** | Instant detection of "spammy" strings. | High false positive rate for creative text. | Logistic weights prevent heuristic over-reliance. |

**Final Mastery**: By combining these three, the model ignores "bad" advice from its individual components when they are uncertain, leading to the **peak accuracy of ~89%** observed in the Alpha Master Benchmark.
