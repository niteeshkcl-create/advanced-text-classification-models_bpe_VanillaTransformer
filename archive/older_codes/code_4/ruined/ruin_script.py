#!/usr/bin/env python3
import random
import os
import sys
from collections import Counter, defaultdict

def ruin_sentence(sentence, top_words_list, prefix_map_top):
    """Applies one or several corruption strategies to a sentence."""
    words = sentence.split()
    if len(words) < 2: 
        return sentence + " ." if sentence else "natural ."
    
    # Do 1-2 corruption passes for more difficulty
    num_passes = random.choice([1, 1, 2])
    
    for _ in range(num_passes):
        if not words: break
        # Prioritize word_swap as it preserves BoW exactly
        strategy = random.choice(['word_swap', 'word_swap', 'prefix_replace', 'word_replace'])
        
        # 1. Word Swap (Swap adjacent words)
        if strategy == 'word_swap' and len(words) >= 2:
            idx = random.randint(0, len(words) - 2)
            words[idx], words[idx+1] = words[idx+1], words[idx]
        
        # 2. Prefix Replace (Replace with TOP word sharing same 2-char prefix)
        elif strategy == 'prefix_replace':
            word_idx = random.randint(0, len(words) - 1)
            orig_word = words[word_idx].lower()
            prefix = orig_word[:2]
            if prefix in prefix_map_top:
                choices = prefix_map_top[prefix]
                if len(choices) > 1:
                    replacement = random.choice(choices)
                    while replacement == orig_word:
                        replacement = random.choice(choices)
                    if words[word_idx][0].isupper():
                        replacement = replacement.capitalize()
                    words[word_idx] = replacement
                else:
                    # Fallback to general replace if prefix match not found
                    strategy = 'word_replace'
            else:
                strategy = 'word_replace'
        
        # 3. Word Replace (General TOP word replacement)
        if strategy == 'word_replace':
            word_idx = random.randint(0, len(words) - 1)
            replacement = random.choice(top_words_list)
            if words[word_idx][0].isupper():
                replacement = replacement.capitalize()
            words[word_idx] = replacement
            
    return " ".join(words)

def main():
    train_path = 'challenge-data/train.txt'
    output_path = 'code_4/ruined/part2.txt'
    
    if not os.path.exists('challenge-data'):
        print("Error: challenge-data/ directory not found.")
        return

    print(f"Building vocabulary and prefix map from {train_path}...")
    counts = Counter()
    try:
        with open(train_path, 'r', encoding='utf-8', errors='replace') as f:
            for i, line in enumerate(f):
                if i >= 100000: break
                parts = line.split('\t')
                if not parts: continue
                original = parts[0]
                counts.update(original.lower().split())
    except Exception as e:
        print(f"Error building vocab: {e}")
    
    top_words_list = [w for w, _ in counts.most_common(5000)]
    if not top_words_list:
        top_words_list = ["the", "a", "is", "in", "it", "to", "of", "and"]

    # Prefix map using ONLY top words
    prefix_map_top = defaultdict(list)
    for w in top_words_list:
        if len(w) >= 2:
            prefix_map_top[w[:2]].append(w)

    print(f"Restoring Phase 1 dataset: {output_path}...")
    try:
        with open(train_path, 'r', encoding='utf-8', errors='replace') as f_in, \
             open(output_path, 'w', encoding='utf-8') as f_out:
            
            for i, line in enumerate(f_in):
                parts = line.split('\t')
                if not parts: continue
                original = parts[0].strip()
                if not original: continue
                
                ruined = ruin_sentence(original, top_words_list, prefix_map_top)
                
                attempts = 0
                while (ruined == original or not ruined) and attempts < 10:
                    ruined = ruin_sentence(original, top_words_list, prefix_map_top)
                    attempts += 1
                
                if ruined == original:
                    ruined = original + " ."
                
                f_out.write(f"{original}\t{ruined}\n")
                if (i + 1) % 250000 == 0:
                    print(f"  Processed {i+1} lines...")
                    sys.stdout.flush()
                    
    except Exception as e:
        print(f"Error during generation: {e}")
        return

    print("Success! High-challenge dataset restored.")

if __name__ == "__main__":
    main()
