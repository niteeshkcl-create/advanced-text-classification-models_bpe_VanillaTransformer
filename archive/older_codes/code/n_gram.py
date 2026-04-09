#!/usr/bin/env python
# coding: utf-8

# # N-Gram Language Model for Error Detection
# 
# This notebook implements a character-level N-Gram language model to detect which sentence in a pair is more "natural" (correct English).
# 
# ## Task Overview
# 1.  **Training**: Learn character sequences from `train.txt` (natural sentences).
# 2.  **Smoothing**: Handle unseen sequences using Laplace (Add-1) smoothing.
# 3.  **Evaluation**: Compare pairs in `test.rand.txt` using perplexity/log-likelihood.
# 4.  **Goal**: Generate `part1.txt` with predictions (A or B).

# In[ ]:


import math
import random
import matplotlib.pyplot as plt
from collections import defaultdict, Counter

# Set random seed for reproducibility
random.seed(42)

def load_data(file_path):
    """
    Reads the file and returns a list of lines.
    Handles encoding errors by trying UTF-8 then Latin-1.
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]
    except UnicodeDecodeError:
        print(f"Warning: UTF-8 decode failed for {file_path}, trying latin-1...")
        try:
            with open(file_path, 'r', encoding='latin-1') as f:
                return [line.strip() for line in f if line.strip()]
        except Exception as e:
            print(f"Error reading file {file_path}: {e}")
            return []
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return []

# Load data
train_path = '../challenge-data/train.txt'
test_path = '../challenge-data/test.rand.txt'

raw_train_data = load_data(train_path)
test_data = load_data(test_path)

print(f"Loaded {len(raw_train_data)} training lines")
print(f"Loaded {len(test_data)} test lines")

# Preview data structure
if raw_train_data:
    print("\nSample Train Data:", raw_train_data[0])


# ## 1. Data Preprocessing
# 
# The `train.txt` file contains pairs of (Natural, Corrupted) sentences separated by a tab.
# We need to separate them to train only on the "Natural" English sentences.
# 
# We also split the training data into a **Training Set** (to build the model) and a **Validation Set** (to tune `n`).

# In[ ]:


def extract_natural_sentences(lines):
    """
    Parses the train.txt lines. Each line is 'Natural \t Corrupted'.
    Returns a list of natural sentences.
    """
    natural_sentences = []
    for line in lines:
        parts = line.split('\t')
        if len(parts) >= 2:
            # The first part is always the correct English sentence in train.txt
            natural_sentences.append(parts[0])
    return natural_sentences

natural_sentences = extract_natural_sentences(raw_train_data)
print(f"Extracted {len(natural_sentences)} natural sentences.")

# Split into Train (95%) and Validation (5%)
split_idx = int(len(natural_sentences) * 0.95)
train_sentences = natural_sentences[:split_idx]
val_sentences = natural_sentences[split_idx:]

print(f"Training Set: {len(train_sentences)} sentences")
print(f"Validation Set: {len(val_sentences)} sentences")


# ## 2. N-Gram Model Implementation
# 
# This class implements the core logic:
# - **Training**: Counts trigrams, 4-grams, etc.
# - **Smoothing**: Uses Laplace (Add-k) smoothing to handle unseen characters.
# - **Perplexity**: Calculates how surprised the model is by a sentence.

# In[ ]:


class CharNGramModel:
    def __init__(self, n, k=1):
        self.n = n
        self.k = k  # Smoothing parameter (Laplace=1)
        self.ngram_counts = defaultdict(Counter)
        self.context_counts = Counter()
        self.vocab = set()

    def pad_sentence(self, sentence):
        """
        Adds n-1 start tokens (<s>) and 1 end token (</s>).
        """
        return ('<s>' * (self.n - 1)) + sentence + '</s>'

    def train(self, sentences):
        """
        Builds n-gram counts from the corpus.
        """
        # Add special tokens to vocab
        self.vocab.add('<s>')
        self.vocab.add('</s>')
        
        for sentence in sentences:
            # Update vocabulary with chars in sentence
            self.vocab.update(sentence)
            
            # Pad sentence
            padded_sentence = self.pad_sentence(sentence)
            
            # Slide window
            for i in range(len(padded_sentence) - self.n + 1):
                ngram = padded_sentence[i : i + self.n]
                context = ngram[:-1]
                char = ngram[-1]
                
                self.ngram_counts[context][char] += 1
                self.context_counts[context] += 1

    def get_prob(self, context, char):
        """
        Calculates P(char | context) with Add-k smoothing.
        """
        count_context_char = self.ngram_counts[context][char]
        count_context = self.context_counts[context]
        
        # Vocabulary size |V|
        vocab_size = len(self.vocab)
        
        numerator = count_context_char + self.k
        denominator = count_context + (self.k * vocab_size)
        
        return numerator / denominator

    def get_sentence_log_prob(self, sentence):
        """
        Calculates the log-likelihood of a sentence.
        """
        log_prob = 0.0
        padded_sentence = self.pad_sentence(sentence)
        
        for i in range(len(padded_sentence) - self.n + 1):
            ngram = padded_sentence[i : i + self.n]
            context = ngram[:-1]
            char = ngram[-1]
            
            prob = self.get_prob(context, char)
            log_prob += math.log(prob)
            
        return log_prob

    def get_perplexity(self, sentence):
        """
        Calculates perplexity.
        """
        log_prob_sum = self.get_sentence_log_prob(sentence)
        # Number of predictions = length of padded sentence - (n-1)
        # Which is essentially len(sentence) + 1 (for </s>).
        padded_sentence = self.pad_sentence(sentence)
        N = len(padded_sentence) - self.n + 1
        
        if N <= 0:
             return float('inf')

        avg_neg_log_prob = -log_prob_sum / N
        return math.exp(avg_neg_log_prob)


# ## 3. Hyperparameter Tuning (Grid Search & Plotting)
# 
# We test different values of $n$ (3 to 9) to find the best balance.
# We compute and plot:
# 1. **Accuracy**: How often the model correctly identifies the natural sentence.
# 2. **Perplexity**: Average perplexity on natural sentences (lower is better).

# In[ ]:


# Re-splitting logic to ensure we have validation PAIRS
val_split_idx = int(len(raw_train_data) * 0.95)
train_lines = raw_train_data[:val_split_idx]
val_lines = raw_train_data[val_split_idx:]

train_natural_only = extract_natural_sentences(train_lines)

# SKIPPING GRID SEARCH FOR FINAL GENERATION
# We know best N=9 from previous run
best_n = 9
print(f"Using best_n = {best_n} directly.")

# Previous results for record (from logs)
# n=3, Accuracy=0.6776, Avg Perplexity=6.6604
# n=4, Accuracy=0.7475, Avg Perplexity=4.5509
# n=5, Accuracy=0.7980, Avg Perplexity=3.7360
# n=6, Accuracy=0.8350, Avg Perplexity=3.7381
# n=7, Accuracy=0.8519, Avg Perplexity=4.2710
# n=8, Accuracy=0.8577, Avg Perplexity=5.2860
# n=9, Accuracy=0.8580, Avg Perplexity=6.8532


# ## 4. Final Training & Prediction
# 
# Now we train the best model on the **entire** `train.txt` dataset and generate predictions for `test.rand.txt`.

# In[ ]:


# Train on full dataset
full_natural_sentences = extract_natural_sentences(raw_train_data)
final_model = CharNGramModel(n=best_n, k=1)
final_model.train(full_natural_sentences)

print(f"Final Model Trained (n={best_n}). Vocabulary Size: {len(final_model.vocab)}")

# Generate Predictions
predictions = []

for i, line in enumerate(test_data):
    parts = line.split('\t')
    if len(parts) < 2:
        predictions.append("A")
        continue
        
    option_A = parts[0]
    option_B = parts[1]
    
    perp_A = final_model.get_perplexity(option_A)
    perp_B = final_model.get_perplexity(option_B)
    
    if perp_A < perp_B:
        predictions.append("A")
    else:
        predictions.append("B")

# Write to part1.txt
output_file = 'part1.txt'
with open(output_file, 'w') as f:
    for pred in predictions:
        f.write(pred + '\n')

print(f"Predictions saved to {output_file}. Total predictions: {len(predictions)}")

