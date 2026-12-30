# Comparison With Reference Studies

| Reference Study | Method Used | What They Cover | What Our Pipeline Adds |
|---|---|---|---|
| Liu et al. (2008) | Isolation Forest | Fast unsupervised point anomaly scoring on tabular data | Adds TreeSHAP reasons, HDBSCAN burst grouping, and PSI drift checks |
| Herreros-Martínez et al. (2025) | IF + k-Means + LIME/SHAP | Enterprise purchase logs (requires choosing k for k-Means) | Replaces k-Means with density-adaptive HDBSCAN (auto-detects bursts, keeps isolated alerts as -1) |
| Ramavath (2025) | Isolation Forest + SHAP | Retail perpetual inventory with local/global SHAP explanations | Extends IF + SHAP with HDBSCAN alert compression (40.76% reduction) and seasonal PSI checks |
| Baisholan et al. (2025) | Scenario-labeled synthetic data + ML + SHAP | Synthetic payment-card fraud benchmarking (FraudX SimS) | Adapts scenario-labeled benchmarking to retail POS (5 archetypes) and evaluates alert-fatigue reduction |

Note: Raw Precision/F1 scores from prior papers are not directly comparable to our 10,532-row synthetic POS benchmark, because each study uses a different dataset, feature set, and anomaly ratio.