# Project Alpha: Phase 8 Report (Code 7)

## Technical Upgrades
- **Non-Local Syntax**: Integrated 1-skip character bigrams to capture English "rhythm."
- **Structural Integrity**: Implemented a fuzzy-matching typo detector against the top-5000 vocabulary.
- **Robustness**: Implemented Unicode-resilient I/O for the competition benchmark.

## Results
- **Validation Accuracy (800k samples)**: **80.06%**
- **Competition Output**: [part1.txt](file:///Users/niteeshkumar/Documents/Noah's RA proj/part1.txt) generated.

## Analysis
The Advanced Technical Hybrid (`code_7`) provides the most "human-like" reasoning of all models, successfully identifying corrupted words that are 1-edit distance away from vocabulary. However, for the specific task of high-speed discriminative detection, the simpler **Model 4** architecture remains the global peak at **~89.36%**. 

This suggests that while skip-grams and fuzzy-matching improve the model's "understanding" of language, the noise profile of this specific corruption task is best captured by harsh statistical gradients (Laplace) rather than structural typo-checking.
