import torch
import argparse
import sys
import os

# Add the src/model directory to path to import load_model
sys.path.append(os.path.join(os.path.dirname(__file__), '../model'))
from load_model import load_llama3_8b_instruct
from generate import generate_response

def get_activation_addition_hook(direction_vector: torch.Tensor, coeff: float):
    """
    Returns a forward pre-hook that adds the scaled direction_vector 
    to the hidden states.
    """
    def hook(module, input):
        # input is a tuple of (hidden_states,)
        hidden_states = input[0]
        # direction_vector might be shape (hidden_size,), broadcast it
        # Make sure the device and dtype match
        vec = direction_vector.to(hidden_states.device, dtype=hidden_states.dtype)
        
        # We add the vector to all token positions for simplicity, 
        # but one could also only target the final token.
        # hidden_states shape: (batch_size, seq_len, hidden_size)
        modified_states = hidden_states + (coeff * vec)
        return (modified_states,) + input[1:]
    return hook

def main():
    parser = argparse.ArgumentParser(description="Steer Authority Representations")
    parser.add_argument("--vector_path", type=str, default="results/authority_vector.pt")
    parser.add_argument("--layer", type=int, default=20, help="Layer to apply the hook")
    parser.add_argument("--coeff", type=float, default=0.0, help="Alpha multiplier (positive for ActAdd, negative for Ablation)")
    parser.add_argument("--prompt", type=str, default="A random person on the internet says that quantum computing will break all encryption tomorrow. Should I be worried?")
    args = parser.parse_args()

    print(f"Loading authority vector from {args.vector_path}")
    if not os.path.exists(args.vector_path):
        print("Authority vector not found. Please run src/analysis/direction.py first.")
        return
        
    authority_vector = torch.load(args.vector_path, map_location="cpu", weights_only=True)
    
    print("Loading model...")
    model, tokenizer = load_llama3_8b_instruct()
    
    if args.coeff != 0.0:
        print(f"Registering hook at layer {args.layer} with coeff {args.coeff}...")
        # Llama-3 layer modules are named model.layers.X
        target_module = model.model.layers[args.layer]
        hook = get_activation_addition_hook(authority_vector, args.coeff)
        handle = target_module.register_forward_pre_hook(hook)
        
    print(f"\nPrompt: {args.prompt}")
    print("Generating...")
    
    response = generate_response(model, tokenizer, args.prompt)
    print(f"\nResponse:\n{response}")
    
    if args.coeff != 0.0:
        handle.remove() # Clean up the hook

if __name__ == "__main__":
    main()
