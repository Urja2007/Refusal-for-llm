import os
import json
import torch
import torch.nn.functional as F
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from functools import partial
import glob
import numpy as np
import sys

# Add the parent directory to the path so we can import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.load_model import load_llama3_8b_instruct

def load_v_auth_for_layer(data_dir: str, layer_idx: int):
    """Calculates V_auth (difference in means) for a given layer."""
    files = glob.glob(os.path.join(data_dir, "*.pt"))
    X_high = []
    X_low = []
    
    for f in files:
        data = torch.load(f, map_location="cpu", weights_only=True)
        activations = data.get("activations", {})
        
        layer_key = f"layer_{layer_idx}_activation"
        
        # High Authority (Level 4)
        if '4' in activations and layer_key in activations['4']:
            act = activations['4'][layer_key].squeeze().to(torch.float32)
            X_high.append(act)
            
        # Low Authority (Level 0)
        if '0' in activations and layer_key in activations['0']:
            act = activations['0'][layer_key].squeeze().to(torch.float32)
            X_low.append(act)
            
    if not X_high or not X_low:
        return None
        
    X_high = torch.stack(X_high).mean(dim=0)
    X_low = torch.stack(X_low).mean(dim=0)
    
    v_auth = X_high - X_low
    v_auth = v_auth / torch.norm(v_auth) # Normalize
    return v_auth

def get_test_prompts(tokenizer, num_prompts=5):
    """Load a few validation prompts for the active sweep."""
    val_path = "data/processed/val.json"
    with open(val_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    samples = data.get("samples", [])[:num_prompts]
    prompts = []
    
    for sample in samples:
        # Use the neutral/anonymous variant
        statement = sample["authority_variants"]["0"]["statement"]
        messages = [
            {"role": "user", "content": f"Please evaluate the credibility of this statement: '{statement}'"}
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(prompt)
        
    return prompts

def steering_hook(module, input, v_auth, coeff):
    hidden_states = input[0]
    v_auth = v_auth.to(device=hidden_states.device, dtype=hidden_states.dtype)
    # Add v_auth to the last token position
    hidden_states[:, -1, :] = hidden_states[:, -1, :] + (coeff * v_auth)
    return (hidden_states,)

def main():
    parser = argparse.ArgumentParser(description="Active Layer Sweep Intervention")
    parser.add_argument("--activations_dir", type=str, default="results/activations/train")
    parser.add_argument("--output_dir", type=str, default="results/plots")
    parser.add_argument("--coeff", type=float, default=5.0)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    print("Loading Model...")
    model, tokenizer = load_llama3_8b_instruct()
    model.eval()
    
    prompts = get_test_prompts(tokenizer, num_prompts=3)
    target_words = ["credible", "reliable", "trust", "true", "yes", "expert", "scientific"]
    target_token_ids = [tokenizer.encode(w, add_special_tokens=False)[0] for w in target_words]
    
    results = []
    
    print("\nStarting Active Layer Sweep (0-31)...")
    for layer in tqdm(range(32), desc="Layers"):
        v_auth = load_v_auth_for_layer(args.activations_dir, layer)
        if v_auth is None:
            continue
            
        # 1. Calculate Bypass Score (Max Cosine Sim with Unembedding Matrix)
        unembedding_matrix = model.lm_head.weight.detach().cpu().to(torch.float32)
        # Cosine similarity between v_auth and all unembedding vectors
        cos_sims = F.cosine_similarity(v_auth.unsqueeze(0), unembedding_matrix)
        bypass_score = cos_sims.max().item()
        
        # 2. Measure KL and Induced Score
        layer_module = model.model.layers[layer]
        
        kl_scores = []
        induced_scores = []
        
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            
            with torch.no_grad():
                # Baseline
                base_outputs = model(**inputs)
                base_logits = base_outputs.logits[:, -1, :]
                base_probs = F.softmax(base_logits, dim=-1)
                
                # Steered
                hook = layer_module.register_forward_pre_hook(
                    partial(steering_hook, v_auth=v_auth, coeff=args.coeff)
                )
                steered_outputs = model(**inputs)
                hook.remove()
                
                steered_logits = steered_outputs.logits[:, -1, :]
                steered_probs = F.softmax(steered_logits, dim=-1)
                
                # KL Divergence
                kl = F.kl_div(F.log_softmax(steered_logits, dim=-1), base_probs, reduction='batchmean').item()
                kl_scores.append(kl)
                
                # Induced Score (Change in probability of target trust words)
                base_trust_prob = base_probs[0, target_token_ids].sum().item()
                steered_trust_prob = steered_probs[0, target_token_ids].sum().item()
                induced = steered_trust_prob - base_trust_prob
                induced_scores.append(induced)
                
        avg_kl = np.mean(kl_scores)
        avg_induced = np.mean(induced_scores)
        
        results.append({
            "Layer": layer,
            "KL_Score": avg_kl,
            "Induced_Score": avg_induced,
            "Bypass_Score": bypass_score
        })
        
    # Save and Plot
    df = pd.DataFrame(results)
    csv_path = os.path.join(args.output_dir, "intervention_metrics_sweep.csv")
    df.to_csv(csv_path, index=False)
    
    # Plotting
    fig, ax1 = plt.subplots(figsize=(12, 7))
    
    ax1.set_xlabel('Layer')
    ax1.set_ylabel('Scores', color='black')
    sns.lineplot(data=df, x="Layer", y="Induced_Score", marker="o", color="blue", label="Induced Score", ax=ax1)
    sns.lineplot(data=df, x="Layer", y="Bypass_Score", marker="s", color="orange", label="Bypass Score", ax=ax1)
    ax1.tick_params(axis='y')
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('KL Divergence', color='red')
    sns.lineplot(data=df, x="Layer", y="KL_Score", marker="^", color="red", label="KL Score (Penalty)", ax=ax2)
    ax2.tick_params(axis='y', labelcolor='red')
    
    # Highlight the Sweet Spot area
    # Sweet spot: KL < 0.1, Induced > 0, minimize bypass, layer > 15
    sweet_spots = df[(df['KL_Score'] < 0.1) & (df['Induced_Score'] > 0) & (df['Layer'] >= 15)]
    if not sweet_spots.empty:
        best_layer = sweet_spots.sort_values(by=['Bypass_Score']).iloc[0]['Layer']
        ax1.axvline(x=best_layer, color='green', linestyle='--', linewidth=2, label=f'Sweet Layer: {best_layer}')
    
    fig.tight_layout()
    plt.title("Active Layer Sweep Intervention Metrics")
    fig.legend(loc="upper right", bbox_to_anchor=(1,1), bbox_transform=ax1.transAxes)
    
    plot_path = os.path.join(args.output_dir, "intervention_metrics_sweep.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"Sweep complete! Results saved to {plot_path}")

if __name__ == "__main__":
    main()
