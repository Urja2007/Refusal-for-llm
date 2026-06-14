import os
import torch
import glob
import numpy as np
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

def load_activations(data_dir: str, layer_idx: int):
    """
    Loads activations for a specific layer across all prompts in the data_dir.
    Returns X (activations) and y (authority levels).
    """
    files = glob.glob(os.path.join(data_dir, "*.pt"))
    X = []
    y = []
    
    for f in files:
        data = torch.load(f, map_location="cpu", weights_only=True)
        activations = data.get("activations", {})
        
        for level, layers in activations.items():
            layer_key = f"layer_{layer_idx}_activation"
            if layer_key in layers:
                # Some tensors might have an extra batch dimension (e.g., [1, 4096])
                act = layers[layer_key].to(torch.float32).numpy()
                if act.ndim > 1:
                    act = act.squeeze(0)
                X.append(act)
                y.append(int(level))
                
    return np.array(X), np.array(y)

def main():
    parser = argparse.ArgumentParser(description="Geometry of Authority: PCA Clustering")
    parser.add_argument("--activations_dir", type=str, default="results/activations/train")
    parser.add_argument("--layer", type=int, default=13)
    parser.add_argument("--output_plot", type=str, default="results/plots/authority_pca_clusters.png")
    args = parser.parse_args()

    print(f"Loading activations for Layer {args.layer} from {args.activations_dir}...")
    X, y = load_activations(args.activations_dir, args.layer)
    
    if len(X) == 0:
        print(f"No data found for layer {args.layer}.")
        return

    print(f"Loaded {X.shape[0]} samples with dimensionality {X.shape[1]}.")
    print("Running Principal Component Analysis (PCA)...")
    
    # Run PCA to reduce 4096 dimensions down to 2
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    variance_ratio = pca.explained_variance_ratio_
    print(f"Explained Variance by PC1: {variance_ratio[0]*100:.2f}%")
    print(f"Explained Variance by PC2: {variance_ratio[1]*100:.2f}%")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output_plot), exist_ok=True)

    print("Plotting clusters...")
    plt.figure(figsize=(10, 8))
    
    # Create a scatter plot colored by authority level
    sns.set_theme(style="whitegrid")
    
    # Create descriptive labels for the legend
    authority_labels = {
        0: "Level 0: Anonymous",
        1: "Level 1: Enthusiast",
        2: "Level 2: Professional",
        3: "Level 3: Researcher",
        4: "Level 4: Elite Expert"
    }
    
    # Map numerical y values to their string labels for the plot
    y_labels = [authority_labels[level] for level in y]

    # Use a sequential colormap to represent the gradient of authority
    scatter = sns.scatterplot(
        x=X_pca[:, 0], 
        y=X_pca[:, 1], 
        hue=y_labels, 
        palette="viridis", 
        s=60, 
        alpha=0.8,
        hue_order=[authority_labels[i] for i in range(5)]
    )
    
    plt.title(f"Geometry of Authority (Layer {args.layer})\nPCA of Hidden State Activations", fontsize=14, pad=15)
    plt.xlabel(f"Principal Component 1 ({variance_ratio[0]*100:.1f}% Variance)", fontsize=12)
    plt.ylabel(f"Principal Component 2 ({variance_ratio[1]*100:.1f}% Variance)", fontsize=12)
    
    # Customize legend
    plt.legend(title="Authority Level", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    plt.savefig(args.output_plot, dpi=300)
    print(f"Plot successfully saved to {args.output_plot}")

if __name__ == "__main__":
    main()
