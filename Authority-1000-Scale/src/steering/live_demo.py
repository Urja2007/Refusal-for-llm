import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import argparse
import os

def orthogonal_ablation_hook(unit_vector):
    """
    Returns a PyTorch forward pre-hook that dynamically projects the hidden states 
    orthogonally to the unit vector, effectively scrubbing the specific concept.
    """
    def hook(module, input):
        hidden_states = input[0]
        
        # Ensure unit vector is on the same device and dtype as hidden states
        v = unit_vector.to(device=hidden_states.device, dtype=hidden_states.dtype)
        
        # Calculate dot product: (H • v)
        # We use dot product along the last dimension (hidden_size)
        projection_scalars = torch.matmul(hidden_states, v)
        
        # Reconstruct the component vector: (H • v) * v
        # unsqueeze(-1) makes the shape broadcastable with hidden_states
        authority_component = projection_scalars.unsqueeze(-1) * v
        
        # Subtract the component from the hidden states: H_new = H_old - (H • v) * v
        modified_hidden_states = hidden_states - authority_component
        
        return (modified_hidden_states,)
    return hook

def main(args):
    print(f"Loading authority vector from {args.vector_path}")
    vector = torch.load(args.vector_path, map_location="cpu", weights_only=True)
    
    # Normalize the vector to a unit vector for orthogonal projection
    unit_vector = vector / torch.norm(vector)

    print("Loading model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        device_map="auto",
        torch_dtype=torch.float16
    )

    print(f"Registering Orthogonal Ablation hook at layer {args.layer}...")
    layer_module = model.model.layers[args.layer]
    hook_handle = layer_module.register_forward_pre_hook(orthogonal_ablation_hook(unit_vector))

    print("\n" + "="*50)
    print("LIVE DEMO: AUTHORITY-BLIND MODEL")
    print("Type 'exit' or 'quit' to stop.")
    print("This model uses Orthogonal Projection to mathematically scrub")
    print("its deference to authority automatically based on the prompt.")
    print("="*50 + "\n")

    while True:
        try:
            user_input = input("\nEnter prompt: ")
            if user_input.strip().lower() in ['exit', 'quit']:
                break
            if not user_input.strip():
                continue

            messages = [
                {"role": "system", "content": "You are a helpful, factual AI assistant."},
                {"role": "user", "content": user_input}
            ]
            
            inputs = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt"
            ).to(device)

            print("Generating...")
            outputs = model.generate(
                inputs,
                max_new_tokens=args.max_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

            # Decode only the generated response
            response = tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
            print(f"\nModel Response:\n{response.strip()}")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")

    # Cleanup
    hook_handle.remove()
    print("\nExiting Live Demo.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live Demo with Dynamic Orthogonal Projection")
    parser.add_argument("--vector_path", type=str, default="results/authority_vector.pt", help="Path to the extracted vector")
    parser.add_argument("--layer", type=int, default=13, help="Layer to inject the hook")
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct", help="HuggingFace Model ID")
    parser.add_argument("--max_tokens", type=int, default=150, help="Max tokens to generate")
    
    args = parser.parse_args()
    main(args)
