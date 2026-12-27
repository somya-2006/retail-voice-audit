## Model Evaluation & Comparison with Reference Literature

### 1. Experimental Summary (Unsupervised IF vs. Supervised RF Benchmark)

Evaluated on the 10,532-row synthetic retail POS benchmark (`10,348` normal receipts, `184` injected anomalies across 5 retail loss archetypes) using 6 engineered features (`price_gap`, `discount_pct`, `discount_zscore`, `quantity`, `is_void_or_override`, `cashier_void_count_10m`):

| Pipeline | Supervision | TP | FP | FN | Precision (%) | Recall (%) | F1 (%) | FPR (%) | ROC-AUC | PR-AUC | Clusters | Alerts to Manager | Alert Reduction (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IF + SHAP** (no HDBSCAN) | Unsupervised | 184 | 27 | 0 | 87.20 | 100.00 | 93.16 | 0.26 | 1.0000 | 0.9984 | 0 | 211 | 0.00 |
| **IF + SHAP + HDBSCAN (Ours)** | Unsupervised | 184 | 27 | 0 | 87.20 | 100.00 | 93.16 | 0.26 | 1.0000 | 0.9984 | 12 | 125 | 40.76 |
| **RF + SHAP** (5-fold CV, no HDBSCAN) | Supervised | 184 | 0 | 0 | 100.00 | 100.00 | 100.00 | 0.00 | 1.0000 | 1.0000 | 0 | 184 | 0.00 |
| **RF + SHAP + HDBSCAN** (5-fold CV) | Supervised | 184 | 0 | 0 | 100.00 | 100.00 | 100.00 | 0.00 | 1.0000 | 1.0000 | 12 | 98 | 46.74 |

**Why Isolation Forest Remains the Production Detector:**  
Random Forest achieves 100% F1 under 5-fold stratified CV only because it trains directly on ground-truth `is_anomaly` labels for the 5 synthetic archetypes. In real retail POS streams, novel fraud patterns and hardware glitches arrive without labels. Supervised RF therefore serves as an **upper-bound oracle benchmark**, while **unsupervised Isolation Forest** (100% recall, 93.16% F1, 0.26% FPR, zero labels required) is the Day-1 production detector.

**Role of HDBSCAN:**  
HDBSCAN runs post-detection strictly within `(terminal_id, sku_id)` groups over 10-minute burst windows (`max_gap_sec=600`, `min_burst_size=3`). Detection metrics remain unchanged while manager alert fatigue drops by **40.76%** for IF (`211 → 125` alerts across 12 clusters) and **46.74%** for RF (`184 → 98` alerts across 12 clusters).

**Architectural Note on Sequence Modeling:**  
The initial project proposal specified a separate sliding-window Sequence Autoencoder for Archetype 3 (*Split-Bill & Void Loop*). By engineering the rolling-window behavioral feature `cashier_void_count_10m` alongside `is_void_or_override`, the unified Isolation Forest pipeline achieved **100% recall on Archetype 3** (and all other archetypes), removing the extra neural training/inference overhead without sacrificing sequence-detection recall.

---

### 2. Comparison Against Previous Reference Work

| Reference Study | Domain & Data | Core Approach | Explainability | Alert Grouping / Deduplication | Drift Guard & Voice Context | Key Difference in Our Pipeline |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Liu et al. (2008)** | General tabular benchmarks | Standard Isolation Forest (point anomaly scoring) | None | None | None | Adds TreeSHAP top-3 explanations, post-detection HDBSCAN burst clustering, PSI drift monitoring, and voice-note cross-checking. |
| **Herreros-Martínez et al. (2025)** | Enterprise purchasing transactions | Isolation Forest + k-Means clustering | LIME / SHAP | k-Means (requires pre-specifying cluster count *k*) | None | Replaces k-Means with density-adaptive **HDBSCAN** scoped by `(terminal_id, sku_id, timestamp)` so burst counts are auto-discovered and isolated anomalies remain unclustered (`-1`) instead of being forced into a cluster. |
| **Ramavath (2025)** | Retail perpetual inventory | SHAP-enhanced Isolation Forest | SHAP | None | None | Extends SHAP-explained IF with **HDBSCAN alert compression** (40.76% reduction), **PSI seasonal drift awareness**, and a **supervised RF upper-bound ablation**. |
| **Baisholan et al. (2025, FraudX SimS)** | Synthetic financial transaction simulation | Scenario-labeled synthetic fraud benchmarking | Framework-level | Not focused on POS burst deduplication | None | Adapts scenario-injected benchmarking to **retail POS loss archetypes** (decimal shift, sweetheart discount, void loops, scanner glitches, voice-verified overrides) and evaluates both detection accuracy and operational alert compression. |
| **Ours (`IF + SHAP + HDBSCAN`)** | Retail POS (10,532 receipts, 5 archetypes) | Unsupervised Isolation Forest (benchmarked against 5-fold CV Random Forest) | TreeSHAP (top-3 features per alert) | Time-windowed HDBSCAN per `(terminal_id, sku_id)` | PSI drift check (`psi_drift_report.json`) + Gemini voice-note matching & LightGBM re-ranking | End-to-end unsupervised detection + explainability + 40.76% alert reduction, validated against a supervised RF oracle. |

> **Note on Cross-Paper Metrics:** Raw Precision, Recall, and F1 figures are not directly comparable across studies because each work evaluates on a different dataset, domain, and anomaly prevalence ratio. Comparisons above therefore focus on methodological capabilities, supervision assumptions, explainability, and operational alert reduction.
