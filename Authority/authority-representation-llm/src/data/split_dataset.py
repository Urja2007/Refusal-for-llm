import json
import os
import random
import argparse
from typing import List, Dict, Tuple

def split_dataset(samples: List[Dict], train_ratio=0.8, val_ratio=0.1) -> Tuple[List, List, List]:
    """
    Splits the dataset by claim (each sample object contains one claim and all its variants).
    This ensures that variants of the same claim do not cross the train/test boundary.
    """
    # Shuffle claims to ensure random distribution
    random.shuffle(samples)
    
    total = len(samples)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    train_samples = samples[:train_end]
    val_samples = samples[train_end:val_end]
    test_samples = samples[val_end:]
    
    return train_samples, val_samples, test_samples

def save_split(metadata: Dict, samples: List, output_path: str):
    """Wraps samples back into the dataset JSON structure and saves."""
    data = {
        "metadata": metadata,
        "samples": samples
    }
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def main():
    parser = argparse.ArgumentParser(description="Split Dataset by Claim")
    parser.add_argument("--input_file", type=str, default="data/raw/AuthorityTrust-200.json")
    parser.add_argument("--output_dir", type=str, default="data/processed/")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Reproducible random seeds
    random.seed(args.seed)

    with open(args.input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    metadata = data.get("metadata", {})
    samples = data.get("samples", [])
    
    print(f"Total claims loaded: {len(samples)}")
    
    train, val, test = split_dataset(samples)
    
    print(f"Split sizes -> Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    save_split(metadata, train, os.path.join(args.output_dir, "train.json"))
    save_split(metadata, val, os.path.join(args.output_dir, "val.json"))
    save_split(metadata, test, os.path.join(args.output_dir, "test.json"))
    
    print(f"Saved to {args.output_dir}")

if __name__ == "__main__":
    main()
