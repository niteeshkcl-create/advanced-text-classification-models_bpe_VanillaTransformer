# Core Model Source Code

This directory contains the primary implementation of the hybrid classification models.

## Key Scripts

- `hybrid_model.py`: The main implementation of the Hybrid BoW + Transformer model. It includes logic for training, evaluation, and inference.
- `master_alpha_eval.py`: A master script for running comprehensive evaluations across different alpha values for the hybrid balance.
- `alpha_eval.py`: Script dedicated to evaluating the effect of the alpha parameter on model performance.
- `eval_transformer_alpha.py`: Evaluates the transformer component's performance alongside varying alpha values.
- `bow_sweep.py`: A utility to sweep across different Bag-of-Words hyper-parameters to find the optimal configuration.
- `perp_calc.py`: Logic for calculating perplexity of the language model components.

## Implementation Details

The models utilize:
- **Byte Pair Encoding (BPE)** for tokenization.
- **Vanilla Transformer** blocks for deep sequence modeling.
- **Bag-of-Words (BoW)** and **n-grams** for capturing local and global statistical features.
- A **hybrid gate** (alpha) that blends the predictions from different model heads.

For detailed technical analysis of these models, refer to the `reports/` directory.
