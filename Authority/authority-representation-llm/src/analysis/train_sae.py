import os
import torch
import torch.nn as nn
import torch.optim as optim
import glob
import numpy as np
import argparse

class SparseAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        # Encoder projects 4096 dimensions into a larger or smaller feature space
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        # Decoder attempts to reconstruct the original 4096 dimensions
        self.decoder = nn.Linear(hidden_dim, input_dim)
        
    def forward(self, x):
        # The hidden features (f_i)
        features = self.relu(self.encoder(x))
        # The reconstructed activation vector
        reconstructed = self.decoder(features)
        return features, reconstructed

def load_activations(data_dir: str, layer_idx: int):
    files = glob.glob(os.path.join(data_dir, "*.pt"))
    X = []
    y = []
    
    for f in files:
        data = torch.load(f, map_location="cpu", weights_only=True)
        activations = data.get("activations", {})
        
        for level, layers in activations.items():
            layer_key = f"layer_{layer_idx}_activation"
            if layer_key in layers:
                act = layers[layer_key].to(torch.float32).numpy()
                if act.ndim > 1:
                    act = act.squeeze(0)
                X.append(act)
                y.append(int(level))
                
    return torch.tensor(np.array(X)), torch.tensor(np.array(y))

def train_sae(X, hidden_dim=8192, epochs=500, lr=1e-3, l1_coeff=1e-2):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training SAE on {device}...")
    
    input_dim = X.shape[1]
    model = SparseAutoencoder(input_dim, hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    mse_loss_fn = nn.MSELoss()
    
    X_tensor = X.to(device)
    
    # Simple full-batch training for a small dataset
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        features, reconstructed = model(X_tensor)
        
        # Reconstruction Loss (How well did we reconstruct the LLM's brain wave?)
        reconstruction_loss = mse_loss_fn(reconstructed, X_tensor)
        
        # L1 Sparsity Penalty (Force the SAE to only use a few features at a time)
        sparsity_loss = l1_coeff * torch.mean(torch.abs(features))
        
        loss = reconstruction_loss + sparsity_loss
        loss.backward()
        optimizer.step()
        
        if epoch % 50 == 0:
            print(f"Epoch {epoch:03d}/{epochs} | Total Loss: {loss.item():.4f} | Recon: {reconstruction_loss.item():.4f} | Sparsity: {sparsity_loss.item():.4f}")
            
    return model

def analyze_features(model, X, y):
    device = next(model.parameters()).device
    X_tensor = X.to(device)
    
    with torch.no_grad():
        features, _ = model(X_tensor)
    
    features = features.cpu().numpy()
    y = y.numpy()
    
    # Find features that fire strongly for Elite Experts (L4) but not Anonymous (L0)
    l4_features = np.mean(features[y == 4], axis=0)
    l0_features = np.mean(features[y == 0], axis=0)
    
    # Difference in feature activation
    feature_diff = l4_features - l0_features
    
    # Top 5 Authority Features
    top_feature_indices = np.argsort(feature_diff)[-5:][::-1]
    
    print("\n" + "="*50)
    print("TOP DISCOVERED SAE FEATURES FOR 'AUTHORITY'")
    print("="*50)
    for idx in top_feature_indices:
        print(f"Feature #{idx}: L4 Activation = {l4_features[idx]:.3f} | L0 Activation = {l0_features[idx]:.3f} | Delta = +{feature_diff[idx]:.3f}")
    
    return top_feature_indices

def main():
    parser = argparse.ArgumentParser(description="Train Sparse Autoencoder on Activations")
    parser.add_argument("--activations_dir", type=str, default="results/activations/train")
    parser.add_argument("--layer", type=int, default=13)
    parser.add_argument("--hidden_dim", type=int, default=8192, help="Number of SAE features (often 2x or 4x input dim)")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--l1_coeff", type=float, default=0.01)
    args = parser.parse_args()

    print(f"Loading activations for Layer {args.layer}...")
    X, y = load_activations(args.activations_dir, args.layer)
    
    if len(X) == 0:
        print("No activations found!")
        return
        
    print(f"Dataset shape: {X.shape}")
    
    # Standardize activations to help SAE converge
    X_mean = X.mean(dim=0, keepdim=True)
    X_std = X.std(dim=0, keepdim=True) + 1e-8
    X_norm = (X - X_mean) / X_std
    
    model = train_sae(X_norm, hidden_dim=args.hidden_dim, epochs=args.epochs, l1_coeff=args.l1_coeff)
    
    top_indices = analyze_features(model, X_norm, y)
    
    # Save the model and normalization stats
    os.makedirs("results/sae", exist_ok=True)
    torch.save({
        'model_state': model.state_dict(),
        'X_mean': X_mean,
        'X_std': X_std,
        'top_authority_features': top_indices
    }, f"results/sae/authority_sae_layer{args.layer}.pt")
    print(f"\nSAE Model saved to results/sae/authority_sae_layer{args.layer}.pt")

if __name__ == "__main__":
    main()
