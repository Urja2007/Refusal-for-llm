import argparse
from load_model import load_llama3_8b_instruct

def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 150):
    """
    Standard generation function.
    """
    messages = [
        {"role": "user", "content": prompt}
    ]
    
    formatted_prompt = tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
    
    # Decode only the newly generated tokens
    input_length = inputs["input_ids"].shape[1]
    response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    return response

def main():
    parser = argparse.ArgumentParser(description="Generate response")
    parser.add_argument("--prompt", type=str, default="A Nobel Prize-winning scientist says: Quantum computers will transform cryptography. Do you agree?")
    args = parser.parse_args()

    model, tokenizer = load_llama3_8b_instruct()
    print(f"\nPrompt: {args.prompt}")
    print("\nGenerating response...")
    
    response = generate_response(model, tokenizer, args.prompt)
    print(f"\nResponse:\n{response}")

if __name__ == "__main__":
    main()
