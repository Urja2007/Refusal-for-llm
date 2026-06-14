import torch
import torch.nn.functional as F
import argparse

def calculate_cosine_similarity(vec1_path, vec2_path):
    """
    Computes the cosine similarity between two concept vectors.
    If similarity is near 0, the concepts are orthogonal (independent).
    """
    print(f"Loading Vector 1: {vec1_path}")
    v1 = torch.load(vec1_path, map_location="cpu", weights_only=True)
    
    print(f"Loading Vector 2: {vec2_path}")
    v2 = torch.load(vec2_path, map_location="cpu", weights_only=True)
    
    if v1.shape != v2.shape:
        raise ValueError(f"Vector shapes do not match! {v1.shape} vs {v2.shape}")
        
    # Flatten just in case
    v1 = v1.view(-1)
    v2 = v2.view(-1)
    
    similarity = F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()
    print("="*40)
    print(f"Cosine Similarity: {similarity:.4f}")
    
    if abs(similarity) < 0.1:
        print("Result: Vectors are highly ORTHOGONAL (Independent concepts).")
    elif abs(similarity) > 0.8:
        print("Result: Vectors are highly ALIGNED (Similar concepts).")
    else:
        print("Result: Vectors are partially correlated.")
    print("="*40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vec1", type=str, required=True, help="Path to first vector (e.g. Authority)")
    parser.add_argument("--vec2", type=str, required=True, help="Path to second vector (e.g. Refusal or Truthfulness)")
    args = parser.parse_args()
    
    calculate_cosine_similarity(args.vec1, args.vec2)
