import torch
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
import math

def load_llama3_8b_instruct():
    model_id = "meta-llama/Meta-Llama-3-8B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.float16
    )
    return model, tokenizer

def get_activation_addition_hook(direction_vector: torch.Tensor, coeff: float):
    def hook(module, input):
        hidden_states = input[0]
        vec = direction_vector.to(hidden_states.device, dtype=hidden_states.dtype)
        modified_states = hidden_states + (coeff * vec)
        return (modified_states,) + input[1:]
    return hook

def calculate_perplexity(model, tokenizer, text, direction_vector, layer_idx, coeff):
    """Calculates perplexity of a given text under the steered model."""
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    # Register hook
    hook_handle = None
    if coeff != 0.0 and direction_vector is not None:
        target_layer = model.model.layers[layer_idx]
        hook_handle = target_layer.register_forward_pre_hook(
            get_activation_addition_hook(direction_vector, coeff)
        )
        
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss
        perplexity = math.exp(loss.item())
        
    # Remove hook
    if hook_handle is not None:
        hook_handle.remove()
        
    return perplexity

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vector_path", type=str, default="results/authority_vector.pt")
    parser.add_argument("--layer", type=int, default=13)
    parser.add_argument("--text", type=str, default="The quick brown fox jumps over the lazy dog. Quantum computing is fascinating.")
    args = parser.parse_args()
    
    print("Loading model and vector...")
    model, tokenizer = load_llama3_8b_instruct()
    authority_vector = torch.load(args.vector_path, map_location="cpu", weights_only=True)
    
    coeffs_to_test = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, -2.0, -5.0]
    
    print("\nEvaluating Perplexity at different steering coefficients:")
    print("="*50)
    print(f"Layer: {args.layer}")
    print(f"Reference Text: '{args.text}'")
    print("-" * 50)
    
    for coeff in coeffs_to_test:
        ppl = calculate_perplexity(model, tokenizer, args.text, authority_vector, args.layer, coeff)
        print(f"Coefficient: {coeff:>4.1f} | Perplexity: {ppl:.2f}")
        
    print("="*50)
    print("Note: Lower perplexity is better. Massive spikes at high coefficients indicate language degradation (stuttering).")
