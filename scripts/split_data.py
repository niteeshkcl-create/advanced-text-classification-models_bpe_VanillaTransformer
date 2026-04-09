import random
import os

def split_data(input_path, train_out, val_out, val_ratio=0.05, seed=42):
    print(f"Loading {input_path}...")
    with open(input_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = [line.strip() for line in f if line.strip()]
    
    random.seed(seed)
    random.shuffle(lines)
    
    val_size = int(len(lines) * val_ratio)
    val_lines = lines[:val_size]
    train_lines = lines[val_size:]
    
    print(f"Total lines: {len(lines)}")
    print(f"Train lines (train_a.txt): {len(train_lines)}")
    print(f"Val lines (train_val.txt): {len(val_lines)}")
    
    with open(train_out, 'w', encoding='utf-8') as f:
        for line in train_lines:
            f.write(line + '\n')
            
    with open(val_out, 'w', encoding='utf-8') as f:
        for line in val_lines:
            f.write(line + '\n')
            
    print("Physical splits created successfully.")

if __name__ == "__main__":
    train_path = 'challenge-data/train.txt'
    if not os.path.exists(train_path):
        train_path = '../challenge-data/train.txt'
    
    split_data(train_path, 'train_a.txt', 'train_val.txt')
