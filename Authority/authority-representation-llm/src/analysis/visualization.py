import os
import torch
import glob
import numpy as np
import argparse
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import umap

def load_activations(data_dir: str, layer_idx: int):
    """Loads activations for a specific layer across all prompts in the data_dir."""
    files = glob.glob(os.path.join(data_dir, "*.pt"))
    X = []
    y = []
    
    for f in files:
        data = torch.load(f, map_location="cpu", weights_only=True)
        activations = data.get("activations", {})
        
        for level, layers in activations.items():
            layer_key = f"layer_{layer_idx}_activation"
            if layer_key in layers:
                X.append(layers[layer_key].to(torch.float32).numpy().flatten())
                y.append(int(level))
                
    return np.array(X), np.array(y)

def plot_pca_umap(X, y, layer, output_dir):
    """Generates and saves PCA and UMAP plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Define colors for levels 0 to 4
    colors = ['red', 'orange', 'yellow', 'green', 'blue']
    target_names = ['Level 0 (Anonymous)', 'Level 1', 'Level 2', 'Level 3', 'Level 4 (Elite)']
    
    # PCA
    print("Running PCA...")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    plt.figure(figsize=(10, 8))
    for i, color, target_name in zip([0, 1, 2, 3, 4], colors, target_names):
        plt.scatter(X_pca[y == i, 0], X_pca[y == i, 1], color=color, alpha=.8, label=target_name)
    plt.legend(loc='best', shadow=False, scatterpoints=1)
    plt.title(f'PCA of Authority Representations (Layer {layer})')
    plt.savefig(os.path.join(output_dir, f'pca_layer_{layer}.png'))
    plt.close()

    # UMAP
    print("Running UMAP...")
    reducer = umap.UMAP(random_state=42)
    X_umap = reducer.fit_transform(X)
    
    plt.figure(figsize=(10, 8))
    for i, color, target_name in zip([0, 1, 2, 3, 4], colors, target_names):
        plt.scatter(X_umap[y == i, 0], X_umap[y == i, 1], color=color, alpha=.8, label=target_name)
    plt.legend(loc='best', shadow=False, scatterpoints=1)
    plt.title(f'UMAP of Authority Representations (Layer {layer})')
    plt.savefig(os.path.join(output_dir, f'umap_layer_{layer}.png'))
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Visualize Authority Representations")
    parser.add_argument("--activations_dir", type=str, default="results/activations/train")
    parser.add_argument("--layer", type=int, default=20)
    parser.add_argument("--output_dir", type=str, default="notebooks/plots")
    args = parser.parse_args()

    X, y = load_activations(args.activations_dir, args.layer)
    if len(X) == 0:
        print("No data found to visualize.")
        return
        
    plot_pca_umap(X, y, args.layer, args.output_dir)
    print(f"Plots saved to {args.output_dir}")

if __name__ == "__main__":
    main()
