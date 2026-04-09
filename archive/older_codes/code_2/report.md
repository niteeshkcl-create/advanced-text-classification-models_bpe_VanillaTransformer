# Sentence Naturalness Detection: Transformer Encoder Implementation

This report details the implementation of a **from-scratch Transformer Encoder** for classifying whether a sentence is "Natural" (proper English) or "Corrupted" (grammatically or structurally ruined).

## 1. Problem Definition
The task is to score two sentences (A vs B) and determine which one is more natural.
- **Input**: A dataset of 1,000,000 sentence pairs.
- **Model Type**: Discriminative Binary Classifier (Encoder-only Transformer).
- **Architecture**: Character-level tokenization + Sinusoidal Positional Encoding + Multi-Head Self-Attention.

---

## 2. Theoretical Framework & Formulas

### A. Character-Level Tokenization
Instead of words, we treat each character (a, b, c, !, ?, space) as a token. This makes the model robust to typos and handle "corrupted" syntax better than word-level models.
- **Vocab Size**: 177 characters.
- **Logic**: Map char $\to$ index $\in [0, 176]$.

### B. Sinusoidal Positional Encoding
Transformers have no innate sense of order (they are sets of tokens). We add positional vectors to the embeddings so the model "knows" where each character is in the sentence.
$$PE_{(pos, 2i)} = \sin(pos / 10000^{2i/d_{model}})$$
$$PE_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d_{model}})$$
This allows the model to generalize to longer sequences than seen during training.

### C. Multi-Head Self-Attention (MHSA)
This is the "brain" of the model. It allows every character to look at every other character to understand context.
- **Formula**: $Attention(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$
- **Intuition**: 
  - $Q$ (Query): What I am looking for.
  - $K$ (Key): What I offer.
  - $V$ (Value): The actual information.
  - The $\sqrt{d_k}$ scaling prevents gradients from vanishing during softmax.

### D. Layer Normalization & Residual Connections
To prevent the "vanishing gradient" problem in deep networks, we use:
$$Output = LayerNorm(x + Sublayer(x))$$
This "shortcut" allows signal to flow directly through the network.

### E. Classification Head
We take the output of the first token (`[CLS]`) as the representation of the entire sentence.
$$Probability = \sigma(Linear(GELU(Linear(\text{CLS\_state}))))$$
where $\sigma$ is the Sigmoid function.

---

## 3. Implementation Details

| Parameter | Value | Reasoning |
| :--- | :--- | :--- |
| **Layers** | 2 | Balanced depth for CPU training speed. |
| **Heads** | 4 | Allows the model to look at 4 different relationships (e.g. grammar, spelling, length). |
| **d_model** | 128 | Vector size for each character. |
| **Optimizer** | AdamW | Standard for Transformers; includes weight decay for regularization. |
| **Loss** | BCEWithLogits | Binary Cross Entropy for classifying Natural (1) vs Corrupted (0). |

---

## 4. Performance & Results

### Final Validation
- **Encoder Pair Accuracy**: **66.07%**
- **N-Gram Baseline (n=9)**: **85.80%**

### Analysis
1. **Convergence**: The model successfully learned useful patterns, rising from random guessing (50%) to 66%.
2. **CPU Bottleneck**: Due to training on CPU, we were limited to 2 epochs and a small model. Deep learning typically requires GPUs and hundreds of epochs to reach peak saturation.
3. **N-Gram Strength**: For fixed text classification with limited training time, N-Grams are extremely hard to beat because they explicitly count character sequences, whereas Transformers must "learn" to count them through weights.

### Visual Results
See `encoder_results.png` for the training curves.
- **Training Loss**: Started high and decreased steadily.
- **Validation Accuracy**: Improved from 50% $\to$ 66%.

---

## 5. Summary of Workflow
1. **Pre-processing**: Flushed 1.9M samples into memory-mapped numpy arrays for zero-overhead loading.
2. **Architecture**: Built the Transformer blocks using raw PyTorch `nn.Module` (no high-level `nn.Transformer` used).
3. **Training**: Used Cosine Annealing learning rate schedule to fine-tune the weights smoothly.
4. **Resuming**: Added checkpointing logic so training can survive laptop sleep or crashes.
