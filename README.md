# Advanced Text Classification Models: BPE & Vanilla Transformer

This repository contains a collection of advanced text classification and language modeling scripts, focusing on hybrid approaches combining Bag-of-Words (BoW), n-grams, and Vanilla Transformer architectures with Byte Pair Encoding (BPE).

## Project Overview

The core objective of this project is to optimize text classification performance through a hybrid model that leverages both linear statistical methods and deep learning transformers.

## Repository Structure

- `src/`: Core implementation of the models (Hybrid BoW + Transformer).
- `scripts/`: Utility scripts for data processing, vocabulary counting, and evaluation.
- `data/`: Dataset storage and preparation scripts (Note: Large datasets are ignored by git).
- `models/`: Saved model weights, parameters, and BPE/BoW vocabularies.
- `results/`: Generated plots, metrics, and submission files.
- `reports/`: Detailed analysis reports and technical deep dives into model performance.
- `archive/`: Previous iterations and experimental versions of the code.

## Getting Started

### Prerequisites

- Python 3.8+
- NumPy
- PyTorch
- Scikit-learn
- Matplotlib (for visualization)

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/niteeshkcl-create/advanced-text-classification-models_bpe_VanillaTransformer.git
   cd advanced-text-classification-models_bpe_VanillaTransformer
   ```

2. (Optional) Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install numpy torch scikit-learn matplotlib
   ```

## Usage

### Training and Evaluation

The main entry point for model evaluation is currently `src/master_alpha_eval.py` or `src/hybrid_model.py`.

```bash
python src/hybrid_model.py
```

Refer to the `src/README.md` for more detailed information on specific model parameters and script usage.

## License

This project is created for research and academic purposes (RA Project).
