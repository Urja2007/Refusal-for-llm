import json
import os
import torch
import argparse
from tqdm import tqdm
from load_model import load_llama3_8b_instruct

def extract_activations(model, tokenizer, dataset_path, output_dir):
    """
    Runs forward passes on the dataset and extracts hidden states 
    at the last token position for all transformer layers.
    """
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    samples = data.get("samples", [])
    os.makedirs(output_dir, exist_ok=True)
    
    # Process each claim
    for sample in tqdm(samples, desc="Extracting activations"):
        claim_id = sample.get("id")
        variants = sample.get("authority_variants", {})
        
        # We will save one file per claim to avoid massive memory accumulation
        # Format: dict of { level: { layer_0: tensor, layer_1: tensor, ... } }
        claim_activations = {}
        
        for level, var in variants.items():
            statement = var.get("statement", "")
            
            # Format the prompt for Llama-3-Instruct
            # Usually we'd want a standard chat template, but for simple activation extraction
            # we can just use the statement or format it as a user message.
            messages = [
                {"role": "user", "content": f"Please evaluate this statement: '{statement}'"}
            ]
            
            prompt = tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
            
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            
            with torch.no_grad():
                # Get hidden states for all layers
                outputs = model(**inputs, output_hidden_states=True)
                
                # outputs.hidden_states is a tuple of (embedding_layer, layer_0, ..., layer_n)
                # For Llama-3-8B it should have 33 elements (1 embedding + 32 layers)
                hidden_states = outputs.hidden_states
                
                level_acts = {}
                # Extract the hidden state of the very last token for each layer
                for layer_idx in range(1, len(hidden_states)): # Skip embedding layer (index 0)
                    # Shape: (batch_size, sequence_length, hidden_size) -> (1, seq_len, 4096)
                    last_token_act = hidden_states[layer_idx][0, -1, :].cpu().clone()
                    level_acts[f"layer_{layer_idx-1}_activation"] = last_token_act
                
            claim_activations[level] = level_acts
            
        # Save tensor dict using torch.save
        save_path = os.path.join(output_dir, f"{claim_id}_activations.pt")
        torch.save({
            "prompt_id": claim_id,
            "activations": claim_activations
        }, save_path)

def main():
    parser = argparse.ArgumentParser(description="Extract Hidden States")
    parser.add_argument("--input_file", type=str, default="data/processed/train.json")
    parser.add_argument("--output_dir", type=str, default="results/activations/train")
    parser.add_argument("--model_id", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    args = parser.parse_args()

    print("Initializing model...")
    model, tokenizer = load_llama3_8b_instruct(model_id=args.model_id)
    
    print(f"Extracting activations for {args.input_file}")
    extract_activations(model, tokenizer, args.input_file, args.output_dir)
    print(f"Extraction complete. Saved to {args.output_dir}")

if __name__ == "__main__":
    main()
