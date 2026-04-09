# Report: Ruined Dataset Generation (`part2.txt`)

This report outlines the technical logic, corruption strategies, and verification results for the 1,000,000-line "ruined" English dataset created for Part 2.

---

## 1. Objective
The goal was to produce a corrupted dataset that challenges the **Hybrid Master Classifier** built in Part 1. The challenge lies in making corruptions that look "natural" to individual components (N-grams, BoW, and Heuristics) while being structurally and semantically broken.

## 2. Core Logic: The "Subtlety-First" Strategy
Initial experiments with aggressive corruptions (Phase 2: chunk swaps, stopword deletion) actually increased model accuracy (~78%), as they created massive "spikes" in character-level log-likelihood that the N-gram model easily detected.

The finalized logic (Phase 1) focuses on **minimizing detection surface area**:
*   **BoW Transparency**: All word replacements are drawn exclusively from the **top-5000 vocabulary** of the training set. This prevents the BoW component from seeing unknown or rare word tokens that would immediately flag the sentence.
*   **Local N-gram Plausibility**: When a word is replaced, the system uses a **2-character prefix map**. The replacement word is guaranteed to share the same starting characters as the original. This preserves local character transitions, keeping the N-gram log-probabilities within a "natural" range.
*   **Global Syntactic Breaking**: **Adjacent Word Swaps** are prioritized. These are particularly effective because they:
    1.  Do not change the Bag-of-Words vector at all.
    2.  Only disrupt the N-gram signal at the specific swap boundary.
    3.  Create an "uncanny" sentence that is clearly wrong to a human but statistically plausible to a simple char-level model.

## 3. Implementation Details
The generation process follow these steps:
1.  **Vocab Building**: Extracts the most common 5000 tokens from `train.txt` to build a "safe" search space.
2.  **Mapping**: Creates a `defaultdict` mapping 2-character prefixes to lists of top-5000 words.
3.  **Corruption Passes**: Each sentence undergoes 1 to 2 random corruption passes.
4.  **Identity Guard**: A strict loop ensures that if the randomized corruption results in the original sentence (or a null string), it is re-ruined until it is unique.

## 4. Final Verification Results

| Metric | Result |
| :--- | :--- |
| **Total Lines** | 1,000,000 |
| **Identical Pairs** | 0 (Every corrupted line is unique) |
| **Baseline Accuracy** | 71.71% (on original `train.txt` ruins) |
| **Challenge Accuracy** | **70.90%** (on `part2.txt` ruins) |
| **Challenge Increase** | **0.81% drop** in classifier performance |

## 5. Earlier Strategy Comparison (Easier to Detect)
During development, an experimental logic phase was tested which resulted in **higher detection accuracy (~78%)**, meaning the ruins were too obvious. The logic used in that attempt included:

1.  **Chunk Swapping**: Swapping multi-word blocks (e.g., 3-4 words). This created large "unnatural spikes" in character-level transition probabilities that the N-gram model caught immediately.
2.  **Stopword Manipulation**: Inserting or deleting common words like *"the"* or *"is"*. These frequent words are pillars of character-level syntax; removing them makes the character sequence extremely improbable to the model.
3.  **Unconstrained Vocabulary**: Using less frequent words from the training set. The Bag-of-Words component easily identifies these as semantic outliers compared to the original natural sentences.

## 6. Conclusion
The dataset `part2.txt` successfully increases the difficulty for the Hybrid Model. By specifically targeting the BoW and char-level N-gram pillars with subtle, vocabulary-constrained edits, we have created a dataset that pushes the limits of "from-scratch" naturalness detection.
