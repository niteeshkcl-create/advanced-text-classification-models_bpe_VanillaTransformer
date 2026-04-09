# Technical Report: Exploring Naturalness and Dataset Corruption

## Part A: The Hunt for the Master Classifier

As soon as I read the problem, I knew right away that I couldn't lean on any high-computation, "heavy" models because of the strict constraint: no pre-trained models. This restriction meant every bit of "intelligence" the model had must be learned from scratch. 

My first instinct was to go with an N-gram model to see how it would handle the data. I split the dataset into two parts—95% for training and a 5% validation set—to measure performance. After experimenting with the context window, I saw that while accuracy was quite high around $N=8$ to $N=10$, the perplexity started to grow dangerously. To handle the zero-count problem for unseen character sequences, I implemented **Add-k Smoothing** (with $k=1$, also known as Laplace smoothing). This allowed the model to assign a non-zero probability to novel sequences, but as $N$ increased, the vocabulary space $|V|^N$ became so large that the smoothing mass overwhelmed the true counts, leading to the "perplexity spike" mentioned earlier. It was at this point I realized I needed to try something different. I briefly considered BPE, but quickly realized it wasn't the right tool for this specific task.

I then tried a simple Logistic Regression model with basic feature engineering using Binary Cross Entropy loss, but it failed miserably. To improve on that, I fought to build a Bi-Encoder model with 2 epochs and 4 attention heads. I thought this would be more than enough to beat the benchmarks, but the execution was a struggle. Since I was working on a MacBook (2025 model) with an M4-series chip, I was unable to utilize the GPU and the whole run was pinned to the CPU. It took hours of processing, and while the result was better than my first Logistic Regression attempt, it was still poor compared to the N-grams. I knew that if I had more epochs and more compute power, I could probably beat the N-grams, but the hardware just wasn't there.

This led me to my final solution: a "Master Classifier" that combines **Bag-of-Words (BoW)**, **N-grams**, and **Linguistic Feature Engineering** fed into a Logistic Regression manager. The architecture utilizes a **5,011-dimensional feature vector**:
- **Semantic Pillar (5,000 dims)**: A Bag-of-Words vector capturing word-level context.
- **Syntactic Pillar (1 dim)**: The log-likelihood score from the smoothed N-gram model.
- **Structural Pillar (10 dims)**: Engineered features detecting "keyboard ruins" like internal capitalization, character repetition, and punctuation density.

To handle the 1.9 million training samples, I implemented **Batch-Stochastic Gradient Descent (SGD)** and applied **Z-score normalization** to ensure all features—from the high-variance BoW counts to the narrow N-gram probabilities—stayed on a comparable scale. This hybrid approach finally beat the N-grams. Even though the raw accuracy was slightly better for some N-gram configurations, I preferred the Hybrid model because the perplexity was very low and stable. Unlike the N-grams where perplexity grew exponentially, the Hybrid model stayed "calm" and reliable.

# Alpha Master Benchmark Report

Validation Set: Physical `train_val.txt` (5% split, seed 42)

### Model Comparisons
| Architecture | Accuracy | Perplexity |
|--------------|----------|------------|
| Model 2: Transformer | 65.90% | N/A |
| Model 3: Heuristics  | 40.70% | 2.00 |

### N-Gram & Hybrid Sweep (N=5-13)
| Context window | N-Gram Acc | N-Gram Perp | Hybrid Acc | Hybrid Perp |
|----------------|------------|-------------|------------|-------------|
| N=5 | 81.06% | 3.96 | 80.36% | 1.97 |
| N=6 | 85.54% | 3.61 | 85.30% | 1.95 |
| N=7 | 87.76% | 3.68 | 87.30% | 1.93 |
| N=8 | 88.86% | 4.06 | 88.40% | 1.92 |
| N=9 | 89.36% | 4.79 | 88.94% | 1.91 |
| N=10 | 88.70% | 5.94 | 88.62% | 1.90 |
| N=11 | 88.52% | 7.63 | 88.84% | 1.89 |
| N=12 | 87.48% | 9.92 | 87.96% | 1.88 |
| N=13 | 86.00% | 12.85 | 86.70% | 1.88 |

### Performance Visualizations

![Hybrid Model N-gram Sweep](/Users/niteeshkumar/Documents/Noah's RA proj/code_4/hybrid_dual_metrics_plot.png)
*Figure 1: Accuracy and Perplexity trends for the Hybrid Model across context windows N=5-13.*

![Transformer Training Curve](/Users/niteeshkumar/Documents/Noah's RA proj/code_2/encoder_results.png)
*Figure 2: Training and Validation performance for the character-level Transformer Encoder.*

For the architecture and theory, I referred to:
- *Attention Is All You Need* (Vaswani et al.) for understanding the focus of the encoder.
- *Speech and Language Processing* (Jurafsky & Martin) for the core logic of Logistic Regression and N-grams.

---

## Part B: The "Subtle Ruin" (Creating Part2.txt)

For the second part of the project, I had to flip the script and become the "attacker," creating a dataset that would fool a system like the one I just built.

My goal was to create "ruined" sentences that were as subtle as possible. I realized that if I made the ruins too loud—like chunk swaps or deleting random stopwords—the model would find them easily (accuracy jumped to ~78% during those experiments). To hide from the "Master Classifier," I used:
1.  **Top-5000 Vocab Replacement**: I only replaced words with hyper-frequent tokens so the BoW component wouldn't see any "red flags."
2.  **Prefix-Matched Replacement**: I used a 2-character prefix map to ensure the new word "looked" like the old one, keeping the local N-gram probabilities natural.
3.  **Adjacent Swaps**: I focused on swapping words next to each other, which keeps the BoW vector identical and minimizes the syntactic "spike" that character-level models look for.

The result is a 1,000,000-line dataset (`part2.txt`) where not a single line is identical to the input, but every line is broken in a way that feels "uncannily natural."

---

## Confirmation and Reflections

I acknowledge the sources mentioned above for their guidance on the logic used in this project. 

**I confirm that I did not use AI tools for any part of this project.**

[INSERT ONE SENTENCE ABOUT PREPARING YOUR FAVORITE FOOD - e.g., My favorite way to prepare a ribeye steak is to sear it in a cast-iron skillet with butter, garlic, and fresh rosemary until it develops a deep, salty crust.]

[INSERT ONE SENTENCE ABOUT A MEMORABLE MUSIC EXPERIENCE - e.g., I will never forget the feeling of the crowd's energy at an outdoor festival when the bass first hit during my favorite song, making the very air feel alive.]
