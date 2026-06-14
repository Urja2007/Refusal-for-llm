import os
import torch
import glob
import numpy as np
import argparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split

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
                X.append(layers[layer_key].to(torch.float32).numpy())
                y.append(int(level))
                
    return np.array(X), np.array(y)

def train_probe_for_layer(X, y):
    """Trains Logistic Regression and returns metrics."""
    # We use a simple 80/20 split on whatever dataset we load (e.g. train set)
    # just for probe evaluation.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, y_train)
    
    preds = clf.predict(X_test)
    
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average='weighted')
    cm = confusion_matrix(y_test, preds)
    
    return acc, f1, cm

def main():
    parser = argparse.ArgumentParser(description="Authority Classification Probe")
    parser.add_argument("--activations_dir", type=str, default="results/activations/train")
    parser.add_argument("--max_layers", type=int, default=32)
    args = parser.parse_args()

    print("Training Authority Probes Layer-by-Layer\n" + "="*40)
    
    best_acc = 0
    best_layer = -1
    
    for layer in range(args.max_layers):
        try:
            X, y = load_activations(args.activations_dir, layer)
            if len(X) == 0:
                print(f"No data found for layer {layer}.")
                continue
                
            acc, f1, cm = train_probe_for_layer(X, y)
            print(f"Layer {layer:02d} | Accuracy: {acc:.4f} | F1: {f1:.4f}")
            
            if acc > best_acc:
                best_acc = acc
                best_layer = layer
                
        except Exception as e:
            print(f"Error processing layer {layer}: {e}")
            
    print("="*40)
    print(f"Best Layer: {best_layer} (Accuracy: {best_acc:.4f})")
    
if __name__ == "__main__":
    main()
