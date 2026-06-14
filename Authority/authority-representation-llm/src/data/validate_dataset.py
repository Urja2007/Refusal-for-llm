import json
import os
import argparse
from collections import Counter
from typing import Dict, Any

def validate_json(filepath: str) -> Dict[str, Any]:
    """1 & 5: Check JSON validity and return loaded data."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            print(f"[Pass] JSON validity: {filepath}")
            return data
    except Exception as e:
        print(f"[Fail] Invalid JSON: {e}")
        return None

def run_validations(data: Dict[str, Any]) -> Dict[str, Any]:
    samples = data.get("samples", [])
    
    # 1. Number of claims
    num_claims = len(samples)
    print(f"Total claims: {num_claims}")

    # 2. Duplicate detection (by ID and by claim string)
    ids = [s.get('id') for s in samples]
    claims_text = [s.get('claim') for s in samples]
    
    id_dups = [item for item, count in Counter(ids).items() if count > 1]
    claim_dups = [item for item, count in Counter(claims_text).items() if count > 1]
    
    print(f"[Check] Duplicate IDs: {len(id_dups)}")
    print(f"[Check] Duplicate claim text: {len(claim_dups)}")

    # 6. Domain balance
    domains = [s.get('domain') for s in samples]
    domain_counts = dict(Counter(domains))
    print(f"[Check] Domain balance: {domain_counts}")

    # Trackers for stats
    authority_counts = Counter()
    total_length = 0
    total_statements = 0
    
    # 3 & 4: Same claim consistency & Missing authority levels
    for s in samples:
        variants = s.get("authority_variants", {})
        
        # 4. Missing authority levels
        expected_levels = ["0", "1", "2", "3", "4"]
        missing_levels = [lvl for lvl in expected_levels if lvl not in variants]
        if missing_levels:
            print(f"[Fail] Missing levels in sample {s.get('id')}: {missing_levels}")

        # 3. Same claim consistency
        # In this dataset format, the 'statement' differs by attributing the source, 
        # but the base 'claim' must exist and align conceptually.
        for lvl, var in variants.items():
            authority_counts[lvl] += 1
            stmt = var.get("statement", "")
            total_length += len(stmt.split())
            total_statements += 1
            
            # Simple consistency check: ensure statement isn't empty
            if not stmt:
                print(f"[Fail] Empty statement in sample {s.get('id')} level {lvl}")

    avg_length = total_length / total_statements if total_statements > 0 else 0

    return {
        "number_of_samples": num_claims,
        "number_per_domain": domain_counts,
        "number_per_authority_level": dict(authority_counts),
        "average_length_words": round(avg_length, 2)
    }

def main():
    parser = argparse.ArgumentParser(description="Validate Dataset")
    parser.add_argument("--input_file", type=str, default="data/raw/AuthorityTrust-200.json")
    parser.add_argument("--output_stats", type=str, default="data/processed/dataset_statistics.json")
    args = parser.parse_args()

    data = validate_json(args.input_file)
    if not data:
        return
        
    stats = run_validations(data)
    
    os.makedirs(os.path.dirname(args.output_stats), exist_ok=True)
    with open(args.output_stats, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=4)
        
    print(f"\nValidation complete. Statistics saved to {args.output_stats}")

if __name__ == "__main__":
    main()
