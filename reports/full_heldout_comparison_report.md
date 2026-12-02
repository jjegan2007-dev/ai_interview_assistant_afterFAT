# Full Held-Out Test Set Evaluation Report (2,814 Cases)

- **Dataset:** [`data/grading_test_5x.jsonl`](file:///d:/IDP%20after%20fat/AI-interview-assistant-trained-/data/grading_test_5x.jsonl) (**2,814** held-out test examples across 469 unique concepts; 30-case `GOLD_STANDARD` excluded)
- **Hardware:** Local `NVIDIA GeForce RTX 3050 A Laptop GPU` (4.00 GB VRAM, CUDA, FP16)
- **Models Evaluated:**
  - **Baseline:** [`models/fine_tuned_interviewer/`](file:///d:/IDP%20after%20fat/AI-interview-assistant-trained-/models/fine_tuned_interviewer) (`690.2s` / ~11.5 min)
  - **New 5x:** [`models/fine_tuned_interviewer_5x/`](file:///d:/IDP%20after%20fat/AI-interview-assistant-trained-/models/fine_tuned_interviewer_5x) (`630.4s` / ~10.5 min)

---

## 1. Overall Metrics Comparison (n = 2,814)

| Metric | Baseline (`fine_tuned_interviewer`) | New 5x (`fine_tuned_interviewer_5x`) | Delta |
| :--- | :---: | :---: | :---: |
| **MAE** | `3.11` (`3.105`) | **`0.26`** (`0.256`) | **-2.85** |
| **RMSE** | `3.67` (`3.673`) | **`0.60`** (`0.596`) | **-3.08** |
| **Held-Out Tier Accuracy** | `44.49%` | **`99.79%`** | **+55.30%** |
| **Exact Score Accuracy** | `0.21%` | **`75.76%`** | **+75.55%** |
| **Macro F1** | `35.64%` | **`99.79%`** | **+64.15%** |
| **Weighted F1** | `35.64%` | **`99.79%`** | **+64.15%** |
| **Eval Runtime (RTX 3050)** | `690.2 s` | `630.4 s` | `-59.8 s` |

---

## 2. Per-Class F1, Precision & Recall (Tiers: `P` = Perfect ≥ 8, `M` = Partial 4–7, `W` = Wrong ≤ 3)

| Tier (Support) | Baseline Precision | Baseline Recall | Baseline F1 | New 5x Precision | New 5x Recall | New 5x F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **P (938)** | `50.94%` | `75.16%` | `60.72%` | `99.79%` | `99.57%` | **`99.68%`** |
| **M (938)** | `38.25%` | `58.32%` | `46.20%` | `100.00%` | `100.00%` | **`100.00%`** |
| **W (938)** | `0.00%` | `0.00%` | `0.00%` | `99.57%` | `99.79%` | **`99.68%`** |

---

## 3. Confusion Matrices (Rows = True Tier, Columns = Predicted Tier)

### Baseline (`fine_tuned_interviewer`)
| True \ Pred | **P** | **M** | **W** |
| :--- | :---: | :---: | :---: |
| **P (938)** | **705** | 233 | 0 |
| **M (938)** | 391 | **547** | 0 |
| **W (938)** | 288 | 650 | **0** |

### New 5x (`fine_tuned_interviewer_5x`)
| True \ Pred | **P** | **M** | **W** |
| :--- | :---: | :---: | :---: |
| **P (938)** | **934** | 0 | 4 |
| **M (938)** | 0 | **938** | 0 |
| **W (938)** | 2 | 0 | **936** |

---

## 4. Domain-Level Breakdown

| Domain (n) | Base MAE | 5x MAE | Base RMSE | 5x RMSE | Base Acc | 5x Acc | Base Macro F1 | 5x Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AI/ML** (372) | `3.02` | **`0.30`** | `3.57` | **`0.80`** | `48.12%` | **`99.19%`** | `38.89%` | **`99.19%`** |
| **Behavioral** (150) | `3.03` | **`0.25`** | `3.58` | **`0.50`** | `48.00%` | **`100.00%`** | `38.82%` | **`100.00%`** |
| **Core CS & OS** (2,172) | `3.13` | **`0.25`** | `3.70` | **`0.54`** | `43.55%` | **`99.91%`** | `34.83%` | **`99.91%`** |
| **Data Structures & Algorithms** (120) | `3.10` | **`0.33`** | `3.70` | **`0.89`** | `45.83%` | **`99.17%`** | `36.00%` | **`99.17%`** |

---

## 5. Difficulty-Level Breakdown

| Difficulty (n) | Base MAE | 5x MAE | Base RMSE | 5x RMSE | Base Acc | 5x Acc | Base Macro F1 | 5x Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Easy** (114) | `3.08` | **`0.31`** | `3.67` | **`0.82`** | `45.61%` | **`99.12%`** | `35.19%` | **`99.12%`** |
| **Medium** (2,682) | `3.11` | **`0.25`** | `3.67` | **`0.57`** | `44.41%` | **`99.85%`** | `35.61%` | **`99.85%`** |
| **Hard** (18) | `3.06` | **`0.50`** | `3.66` | **`1.90`** | `50.00%` | **`94.44%`** | `38.91%` | **`94.41%`** |

