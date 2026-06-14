import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def load_llama3_8b_instruct(model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct", device: str = "cuda"):
    """
    Loads Llama-3-8B-Instruct model and tokenizer.
    Requires huggingface-cli login and sufficient VRAM or quantization.
    """
    print(f"Loading {model_id} on {device}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    # We use bfloat16 for efficient inference if supported
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else "cpu"
    )
    
    model.eval()
    return model, tokenizer

if __name__ == "__main__":
    # Test loading
    # Warning: this requires access to the meta-llama repository and sufficient memory.
    try:
        model, tokenizer = load_llama3_8b_instruct()
        print("Model loaded successfully!")
        print(f"Number of parameters: {model.num_parameters() / 1e9:.2f} B")
    except Exception as e:
        print(f"Failed to load model: {e}")
