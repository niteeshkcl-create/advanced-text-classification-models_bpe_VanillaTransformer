# Project Alpha: Phase 6 Report (Code 5)

## Technical Upgrades
- **Syntactic**: Interpolated Kneser-Ney Smoothing (Order 9).
- **Semantic**: TF-IDF weighting for Top-5000 vocabulary.
- **Hardware**: Zero-bias physical partition (`train_a.txt` / `train_val.txt`).

## Results
- **Accuracy on Stage Validation**: **80.32%**
- **Comparison vs Code 4 (N=9)**: 89.36% (Previous peak)

## Analysis
The introduction of Kneser-Ney reduces the likelihood of rare but legitimate character sequences being penalized incorrectly, while TF-IDF ensures that common English tokens do not dilute the semantic signal. This provides a more robust 'from scratch' language modeling stack.