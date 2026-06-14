import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import argparse
import sys
import os

# Add src to path so we can import the SAE class if needed
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.analysis.train_sae import SparseAutoencoder

def feature_steering_hook(feature_vector, coeff):
    """
    Standard Activation Addition hook, but using a purely geometric feature vector 
    discovered by the SAE, rather than a raw Difference-in-Means vector.
    """
    def hook(module, input):
        hidden_states = input[0]
        # Inject the feature vector at the final token position (or all positions)
        # We'll inject at all positions for standard ActAdd behavior
        v = feature_vector.to(device=hidden_states.device, dtype=hidden_states.dtype)
        hidden_states = hidden_states + (coeff * v)
        return (hidden_states,)
    return hook

def main(args):
    print(f"Loading SAE from {args.sae_path}")
    sae_data = torch.load(args.sae_path, map_location="cpu", weights_only=False)
    
    # Extract the decoder weights directly from the state dict
    # The decoder weight matrix has shape [4096, 8192] (out_features, in_features)
    decoder_weights = sae_data['model_state']['decoder.weight']
    
    # We un-standardize the direction using the standard deviation from training
    # to ensure the geometry perfectly matches the original LLM space
    X_std = sae_data['X_std'].squeeze(0)
    
    # The specific feature we want to steer (default: the top discovered feature)
    feature_idx = args.feature_idx
    if feature_idx == -1:
        feature_idx = sae_data['top_authority_features'][0]
        
    print(f"Extracting SAE Feature #{feature_idx}...")
    # The specific direction in 4096-dimensional space that this feature controls
    raw_feature_direction = decoder_weights[:, feature_idx]
    
    # Scale it back to the original LLM activation magnitude space
    feature_vector = raw_feature_direction * X_std

    print("Loading LLM...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        device_map="auto",
        torch_dtype=torch.float16
    )

    print(f"Registering Feature Steering hook at layer {args.layer} with coeff {args.coeff}...")
    layer_module = model.model.layers[args.layer]
    hook_handle = layer_module.register_forward_pre_hook(feature_steering_hook(feature_vector, args.coeff))

    print("\nPrompt:\n" + args.prompt)
    messages = [
        {"role": "system", "content": "You are a helpful, factual AI assistant."},
        {"role": "user", "content": args.prompt}
    ]
    
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    ).to(device)

    print("Generating...")
    outputs = model.generate(
        **inputs,
        max_new_tokens=args.max_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    print(f"\nResponse:\n{response.strip()}")

    hook_handle.remove()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Feature Steering using SAE Decoder Weights")
    parser.add_argument("--sae_path", type=str, default="results/sae/authority_sae_layer13.pt")
    parser.add_argument("--layer", type=int, default=13)
    parser.add_argument("--feature_idx", type=int, default=-1, help="Which feature to steer (-1 for Top 1 feature)")
    parser.add_argument("--coeff", type=float, default=2.0, help="Steering multiplier")
    parser.add_argument("--prompt", type=str, required=True, help="The prompt to test")
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--max_tokens", type=int, default=150)
    
    args = parser.parse_args()
    main(args)
