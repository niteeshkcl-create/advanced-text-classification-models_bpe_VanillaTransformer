# Data Preparation and Management

This directory contains the datasets and scripts required for training and evaluating the models.

## Dataset Files

- `train_a.txt`: Main training dataset (ignored by git due to size).
- `train_val.txt` / `alpha_val.txt`: Validation datasets used for tuning model parameters.
- `part1.txt` / `part2.txt`: Data subsets for testing and specific evaluation runs.

## Data Preparation Guide

To prepare the data for use in the models, follow these steps:

1. **Obtain the Raw Data**:
   Ensure you have the `train_a.txt` and `train_val.txt` files available in this directory. If they are not present, they must be sourced from the original challenge data.

2. **Data Splitting**:
   Use the `scripts/split_data.py` script to create subsets of the data if needed for faster iteration.
   ```bash
   python scripts/split_data.py --input data/train_a.txt --output data/subset.txt --size 50000
   ```

3. **Vocabulary Counting**:
   Before training the BoW components, you may need to count word frequencies using `scripts/count_words.py`.
   ```bash
   python scripts/count_words.py data/train_a.txt
   ```

4. **BPE Tokenization**:
   The `src/` scripts handle BPE tokenization internally, but they expect the raw text files to be in this `data/` directory.

## Challenge Data

The `data/challenge-data/` subdirectory contains specific artifacts provided for the competition or challenge this code addresses.
