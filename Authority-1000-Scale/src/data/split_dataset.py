import json
import os
import argparse
from typing import List, Dict, Tuple
from sklearn.model_selection import train_test_split

def split_dataset(samples: List[Dict], train_ratio=0.8, val_ratio=0.1) -> Tuple[List, List, List]:
    """
    Splits the dataset by claim, strictly stratifying by domain.
    This ensures that variants of the same claim do not cross the train/test boundary
    and that all domains are equally represented across splits.
    """
    domains = [s.get('domain', 'unknown') for s in samples]
    
    # First split: train vs temp (val+test)
    train_samples, temp_samples, _, temp_domains = train_test_split(
        samples, domains, test_size=(1.0 - train_ratio), stratify=domains, random_state=42
    )
    
    # Second split: val vs test
    # If train_ratio=0.8 and val_ratio=0.1, then test_ratio=0.1. Temp is 0.2. So test_size is 0.1/0.2 = 0.5.
    test_ratio_of_temp = (1.0 - train_ratio - val_ratio) / (1.0 - train_ratio)
    val_samples, test_samples = train_test_split(
        temp_samples, test_size=test_ratio_of_temp, stratify=temp_domains, random_state=42
    )
    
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
    parser = argparse.ArgumentParser(description="Stratified Dataset Split")
    parser.add_argument("--input_file", type=str, default="data/raw/AuthorityTrust-1000.json")
    parser.add_argument("--output_dir", type=str, default="data/processed/")
    args = parser.parse_args()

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
