import os
import torch
import glob
import numpy as np
import argparse

def compute_authority_direction(data_dir: str, target_layer: int, high_level: str = "4", low_level: str = "0"):
    """
    Computes the authority vector: mean(high_authority) - mean(low_authority)
    for a given layer.
    """
    files = glob.glob(os.path.join(data_dir, "*.pt"))
    high_acts = []
    low_acts = []
    
    for f in files:
        data = torch.load(f, map_location="cpu", weights_only=True)
        activations = data.get("activations", {})
        
        layer_key = f"layer_{target_layer}_activation"
        
        if high_level in activations and layer_key in activations[high_level]:
            high_acts.append(activations[high_level][layer_key].to(torch.float32).numpy())
            
        if low_level in activations and layer_key in activations[low_level]:
            low_acts.append(activations[low_level][layer_key].to(torch.float32).numpy())
            
    if not high_acts or not low_acts:
        raise ValueError(f"Could not find activations for levels {high_level} and/or {low_level} at layer {target_layer}.")
        
    mean_high = np.mean(high_acts, axis=0)
    mean_low = np.mean(low_acts, axis=0)
    
    direction = mean_high - mean_low
    return torch.tensor(direction)

def main():
    parser = argparse.ArgumentParser(description="Compute Authority Direction")
    parser.add_argument("--activations_dir", type=str, default="results/activations/train")
    parser.add_argument("--layer", type=int, default=20, help="The best layer identified by probe.py")
    parser.add_argument("--output_file", type=str, default="results/authority_vector.pt")
    args = parser.parse_args()

    print(f"Computing authority direction for layer {args.layer}...")
    try:
        direction_vec = compute_authority_direction(args.activations_dir, args.layer)
        os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
        torch.save(direction_vec, args.output_file)
        print(f"Success! Authority direction vector saved to {args.output_file}")
        print(f"Vector shape: {direction_vec.shape}")
        
    except Exception as e:
        print(f"Failed to compute direction: {e}")

if __name__ == "__main__":
    main()
