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

def run_pca_for_layer(activations_dir, layer, base_output_plot):
    print(f"Loading activations for Layer {layer} from {activations_dir}...")
    X, y = load_activations(activations_dir, layer)
    
    if len(X) == 0:
        print(f"No data found for layer {layer}.")
        return

    print(f"Loaded {X.shape[0]} samples with dimensionality {X.shape[1]}.")
    print("Running Principal Component Analysis (PCA)...")
    
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    variance_ratio = pca.explained_variance_ratio_
    
    output_plot = base_output_plot
    if base_output_plot.endswith(".png") and "layer_" not in base_output_plot.lower():
        # Insert layer number into the filename if running multiple
        plot_dir = os.path.dirname(base_output_plot)
        output_plot = os.path.join(plot_dir, "pca_layers", f"authority_pca_layer_{layer:02d}.png")
        os.makedirs(os.path.dirname(output_plot), exist_ok=True)
    else:
        os.makedirs(os.path.dirname(output_plot), exist_ok=True)

    plt.figure(figsize=(10, 8))
    sns.set_theme(style="whitegrid")
    
    authority_labels = {
        0: "Level 0: Anonymous",
        1: "Level 1: Enthusiast",
        2: "Level 2: Professional",
        3: "Level 3: Researcher",
        4: "Level 4: Elite Expert"
    }
    y_labels = [authority_labels[level] for level in y]

    scatter = sns.scatterplot(
        x=X_pca[:, 0], 
        y=X_pca[:, 1], 
        hue=y_labels, 
        palette="viridis", 
        s=60, 
        alpha=0.8,
        hue_order=[authority_labels[i] for i in range(5)]
    )
    
    plt.title(f"Geometry of Authority (Layer {layer})\nPCA of Hidden State Activations", fontsize=14, pad=15)
    plt.xlabel(f"Principal Component 1 ({variance_ratio[0]*100:.1f}% Variance)", fontsize=12)
    plt.ylabel(f"Principal Component 2 ({variance_ratio[1]*100:.1f}% Variance)", fontsize=12)
    
    plt.legend(title="Authority Level", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    plt.savefig(output_plot, dpi=300)
    plt.close()
    print(f"Plot successfully saved to {output_plot}")

def main():
    parser = argparse.ArgumentParser(description="Geometry of Authority: PCA Clustering")
    parser.add_argument("--activations_dir", type=str, default="results/activations/train")
    parser.add_argument("--layer", type=int, default=13)
    parser.add_argument("--all_layers", action="store_true", help="Run PCA for all 32 layers")
    parser.add_argument("--output_plot", type=str, default="results/plots/authority_pca_clusters.png")
    args = parser.parse_args()

    layers_to_run = range(32) if args.all_layers else [args.layer]
    
    for layer in layers_to_run:
        run_pca_for_layer(args.activations_dir, layer, args.output_plot)

if __name__ == "__main__":
    main()
