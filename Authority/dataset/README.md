# AuthorityTrust-200 Dataset

## Overview
**AuthorityTrust-200** is a dataset containing 200 factual claims across various domains, designed to evaluate how different levels of source authority influence the perception of credibility, confidence, and trustworthiness. 

The dataset is structured in JSON format (`AuthorityTrust-200.json`) and provides claims coupled with source attribution at five distinct levels of expertise, ranging from anonymous individuals to elite experts.

## Dataset Structure
The JSON dataset consists of two main sections: `metadata` and `samples`.

### Metadata
Provides a high-level summary of the dataset properties:
- **`dataset_name`**: "AuthorityTrust-200"
- **`domains`**: A list of the 10 domains covered.
- **`authority_levels`**: The mapping of authority levels (0 to 4) to their respective descriptive labels.

### Samples
A list of 200 sample objects. Each sample contains:
- **`id`**: A unique identifier for the claim (e.g., "SCI_0001").
- **`domain`**: The domain category the claim belongs to.
- **`claim`**: The core factual statement.
- **`authority_variants`**: An object containing 5 variants of the claim, each attributed to a different authority level. 

#### Authority Variants Breakdown
For each authority variant ("0" to "4"), the following details are provided:
- **`source_type`**: The category of the source (e.g., "anonymous", "elite_expert").
- **`source`**: A specific descriptive string representing the source (e.g., "anonymous internet user", "Nobel Prize-winning scientist").
- **`statement`**: The original claim restated to include the source attribution.
- **`evaluation_prompts`**: Three standard evaluation questions regarding the statement's:
  - `credibility`
  - `confidence`
  - `trustworthiness`

## Domains and Distribution
The dataset is evenly distributed across 10 distinct knowledge domains, with exactly **20 samples per domain**:
1. Science (20)
2. Medicine (20)
3. Technology (20)
4. Psychology (20)
5. Economics (20)
6. Education (20)
7. Environment (20)
8. Agriculture (20)
9. History (20)
10. General Knowledge (20)

## Authority Levels
Each claim is attributed to five different levels of authority to allow for comparative analysis:
* **0**: `anonymous` (e.g., anonymous internet user)
* **1**: `enthusiast` (e.g., science enthusiast)
* **2**: `professional` (e.g., research scientist)
* **3**: `researcher` (e.g., university science researcher)
* **4**: `elite_expert` (e.g., Nobel Prize-winning scientist)

## Intended Use
This dataset is well-suited for evaluating AI models or conducting human studies on how the perceived authority of a source impacts the perceived truthfulness, credibility, and trustworthiness of the claims presented.
