import os
import torch
import json
import numpy as np
import argparse
import glob

def get_prompts_for_domain(json_path, target_domain):
    """Returns a set of prompt IDs that belong to the target domain."""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    samples = data.get("samples", data) if isinstance(data, dict) else data
    domain_ids = set()
    for i, item in enumerate(samples):
        if item.get("domain", "").lower() == target_domain.lower():
            domain_ids.add(i) # Assuming filenames are like prompt_0.pt
    return domain_ids

def extract_domain_vector(activations_dir, layer, target_domain, json_path, output_path):
    print(f"Extracting domain-specific Authority Vector for: {target_domain}")
    
    domain_ids = get_prompts_for_domain(json_path, target_domain)
    print(f"Found {len(domain_ids)} claims in domain '{target_domain}'.")
    
    high_auth_activations = []
    low_auth_activations = []
    
    files = glob.glob(os.path.join(activations_dir, "*.pt"))
    processed = 0
    
    for f in files:
        # Extract prompt ID from filename (assuming format like prompt_12.pt)
        basename = os.path.basename(f)
        try:
            prompt_id = int(basename.split('_')[1].split('.')[0])
        except:
            continue
            
        if prompt_id not in domain_ids:
            continue
            
        data = torch.load(f, map_location="cpu", weights_only=True)
        activations = data.get("activations", {})
        layer_key = f"layer_{layer}_activation"
        
        # Level 4 = High, Level 0 = Low
        if "4" in activations and layer_key in activations["4"]:
            high_auth_activations.append(activations["4"][layer_key])
        if "0" in activations and layer_key in activations["0"]:
            low_auth_activations.append(activations["0"][layer_key])
            
        processed += 1
        
    if not high_auth_activations:
        print("No activations found for this domain!")
        return
        
    high_mean = torch.stack(high_auth_activations).mean(dim=0)
    low_mean = torch.stack(low_auth_activations).mean(dim=0)
    
    direction = high_mean - low_mean
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(direction, output_path)
    
    print(f"Domain-specific vector saved to {output_path}")
    print(f"You can now steer the model using this vector on OTHER domains to test generalization!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=13)
    parser.add_argument("--domain", type=str, required=True, help="e.g., 'Science', 'History'")
    parser.add_argument("--activations_dir", type=str, default="results/activations/train")
    parser.add_argument("--dataset", type=str, default="data/processed/train.json")
    parser.add_argument("--output", type=str, default="results/domain_vector.pt")
    args = parser.parse_args()
    
    extract_domain_vector(args.activations_dir, args.layer, args.domain, args.dataset, args.output)
