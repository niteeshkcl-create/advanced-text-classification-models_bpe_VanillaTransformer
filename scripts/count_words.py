import string
from collections import Counter

train_path = 'challenge-data/train.txt'
punctuation = set(string.punctuation)

total_words = 0
unique_words = Counter()

print("Processing train.txt...")
with open(train_path, 'r', encoding='utf-8', errors='ignore') as f:
    for line in f:
        line = line.strip()
        if not line: continue
        # Only take the natural sentence (first column)
        parts = line.split('\t')
        if not parts: continue
        text = parts[0].lower()
        tokens = text.split()
        for t in tokens:
            t_strip = "".join(c for c in t if c not in punctuation)
            if t_strip:
                total_words += 1
                unique_words[t_strip] += 1

# Sort by frequency
sorted_counts = sorted(unique_words.items(), key=lambda x: x[1], reverse=True)

print(f"Total words: {total_words}")
print(f"Unique words: {len(unique_words)}")

print("\n--- Coverage Analysis ---")
cumulative = 0
checkpoints = [2000, 3000, 5000, 10000, 20000, 50000]
current_idx = 0

for i, (word, count) in enumerate(sorted_counts):
    cumulative += count
    pos = i + 1
    if current_idx < len(checkpoints) and pos == checkpoints[current_idx]:
        percentage = (cumulative / total_words) * 100
        print(f"Top {pos} words cover {percentage:.2f}% of total tokens")
        current_idx += 1

# Total coverage for 195k
print(f"Top {len(sorted_counts)} words cover 100.00% of total tokens")
