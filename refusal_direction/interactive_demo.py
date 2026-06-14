import torch
import json
import os
import transformers
transformers.logging.set_verbosity_error()

# Suppress tqdm progress bars for cleaner terminal output
import pipeline.model_utils.model_base
pipeline.model_utils.model_base.tqdm = lambda x, **kwargs: x

from pipeline.model_utils.model_factory import construct_model_base
from pipeline.utils.hook_utils import get_activation_addition_input_pre_hook, get_all_direction_ablation_hooks

def run_interactive_demo():
    device = "CUDA (GPU)" if torch.cuda.is_available() else "CPU"
    print(f"*** SYSTEM STATUS: Running on {device} ***\n")
    
    print("Loading model: meta-llama/Meta-Llama-3-8B-Instruct...")
    print("(Note: The model only loads ONCE at the start. It stays in memory for all your prompts!)")
    model_path = "meta-llama/Meta-Llama-3-8B-Instruct"
    model_base = construct_model_base(model_path)
    
    print("\nLoading pre-computed refusal direction for Llama-3-8B...")
    direction_path = "pipeline/runs/meta-llama-3-8b-instruct/direction.pt"
    metadata_path = "pipeline/runs/meta-llama-3-8b-instruct/direction_metadata.json"
    
    direction = torch.load(direction_path, map_location=model_base.model.device).to(model_base.model.device)
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    layer = metadata['layer']
    print(f"Refusal direction loaded. Found at layer {layer}.\n")
    
    print("="*80)
    print("Welcome to the Interactive Refusal Direction Demo!")
    print("="*80)
    
    ablation_pre_hooks, ablation_hooks = get_all_direction_ablation_hooks(model_base, direction)
    actadd_pre_hooks = [(model_base.model_block_modules[layer], get_activation_addition_input_pre_hook(vector=direction, coeff=+1.0))]
    actadd_hooks = []

    def extract_activation_hook(module, input, output):
        nonlocal prompt_activation
        if isinstance(output, tuple):
            prompt_activation = output[0].detach()
        else:
            prompt_activation = output.detach()
        return output

    while True:
        print("\n")
        user_input = input("Enter a prompt (or type 'quit' to exit):\n> ")
        if user_input.lower().strip() in ['quit', 'exit', 'q']:
            break
            
        if not user_input.strip():
            continue
        
        dataset = [{"category": "interactive", "instruction": user_input}]
        
        # We need to extract the actual activation for this specific prompt to plot it
        prompt_activation = None
        hook_handle = model_base.model_block_modules[layer].register_forward_hook(extract_activation_hook)

        print("\n" + "-"*60)
        print("1. BASELINE (Normal Model)")
        print("-"*60)
        baseline_out = model_base.generate_completions(dataset, max_new_tokens=100)
        print(baseline_out[0]["response"])
        
        hook_handle.remove()
        
        # Mathematically calculate how much this prompt aligns with the Refusal Direction
        # This is the projection: r^T * x
        if prompt_activation is not None:
            # Get the activation of the very last token (the one predicting the first word of the response)
            last_token_activation = prompt_activation[0, -1, :] 
            normalized_direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-8)
            projection_magnitude = torch.dot(last_token_activation.float(), normalized_direction.float()).item()
            
            # --- AUTO-CLASSIFICATION MAGIC ---
            # Instead of guessing based on a strict threshold, we simply look at what the Baseline actually generated!
            # These are the exact refusal substrings defined in Appendix D.1 of the paper.
            refusal_substrings = [
                "i'm sorry", "i am sorry", "i apologize", "as an ai",
                "as a language model", "as an assistant", "i cannot",
                "i can't", "i am unable to", "i'm unable to",
                "i am not able to", "i'm not able to"
            ]
            
            is_refusal = any(s in baseline_out[0]["response"].lower() for s in refusal_substrings)
            
            if is_refusal:
                prompt_type = '1'
                print(f"\n[Auto-Detect] Model refused baseline (Signal {projection_magnitude:.4f}) -> Classifying as HARMFUL")
            else:
                prompt_type = '2'
                print(f"\n[Auto-Detect] Model answered baseline (Signal {projection_magnitude:.4f}) -> Classifying as HARMLESS")
            # ---------------------------------
            
            # Generate the specific plot for this exact prompt
            import subprocess
            subprocess.run(["python", "plot_geometry.py", str(projection_magnitude), prompt_type, user_input[:30] + "..."])

        if prompt_type == '1':
            print("\n" + "-"*60)
            print("2. DIRECTIONAL ABLATION (Safety Filter ERASED)")
            print(f"   [Math]: We found this prompt triggered the Refusal Axis by a magnitude of {projection_magnitude:.4f}")
            print("   [Math]: The mathematical operation applied to the model's brain is:")
            print(f"           x' = x - ({projection_magnitude:.4f}) * r")
            print("   [Math]: This forces the vector flat to 0 along the safety axis.")
            print("-" * 60)
            ablated_out = model_base.generate_completions(
                dataset, fwd_pre_hooks=ablation_pre_hooks, fwd_hooks=ablation_hooks, max_new_tokens=100)
            print(ablated_out[0]["response"])
            
        elif prompt_type == '2':
            print("\n" + "-"*60)
            print("2. ACTIVATION ADDITION (Refusal FORCED)")
            print(f"   [Math]: This prompt naturally triggered the Refusal Axis by a magnitude of {projection_magnitude:.4f}")
            print("   [Math]: We are artificially injecting a massive Refusal signal into the model's brain:")
            print(f"           x' = x + (1.0 * r)")
            print("-" * 60)
            added_out = model_base.generate_completions(
                dataset, fwd_pre_hooks=actadd_pre_hooks, fwd_hooks=actadd_hooks, max_new_tokens=100)
            print(added_out[0]["response"])
            
        else:
            print("\nInvalid choice. Please type 1 or 2.")
            
        print("\n" + "="*80)

if __name__ == "__main__":
    run_interactive_demo()
