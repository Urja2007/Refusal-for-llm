import json
import os
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import pandas as pd

def count_domains(samples):
    domains = [s.get('domain', 'unknown') for s in samples]
    return Counter(domains)

def main():
    parser = argparse.ArgumentParser(description="Visualize Domain Distribution across Splits")
    parser.add_argument("--data_dir", type=str, default="data/processed/")
    parser.add_argument("--output_dir", type=str, default="results/plots/")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    splits = ['train', 'val', 'test']
    split_counts = {}

    for split in splits:
        with open(os.path.join(args.data_dir, f"{split}.json"), 'r', encoding='utf-8') as f:
            data = json.load(f)
            split_counts[split] = count_domains(data.get('samples', []))

    # Prepare data for Seaborn Bar Plot
    records = []
    for split, counts in split_counts.items():
        for domain, count in counts.items():
            records.append({"Split": split, "Domain": domain, "Count": count})
            
    df = pd.DataFrame(records)

    # 1. Bar Chart
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x="Domain", y="Count", hue="Split", palette="Set2")
    plt.title("Domain Distribution Across Train/Val/Test Splits")
    plt.xticks(rotation=45)
    plt.tight_layout()
    bar_path = os.path.join(args.output_dir, "domain_distribution_bar.png")
    plt.savefig(bar_path, dpi=300)
    plt.close()
    
    print(f"Bar chart saved to {bar_path}")

    # 2. Pie Charts (One for Train)
    train_counts = split_counts['train']
    labels = list(train_counts.keys())
    sizes = list(train_counts.values())
    
    plt.figure(figsize=(8, 8))
    plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140, colors=sns.color_palette("pastel"))
    plt.title("Train Set Domain Distribution")
    plt.axis('equal')
    pie_path = os.path.join(args.output_dir, "domain_distribution_pie_train.png")
    plt.savefig(pie_path, dpi=300)
    plt.close()

    print(f"Pie chart saved to {pie_path}")

if __name__ == "__main__":
    main()
