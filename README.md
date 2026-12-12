# Dark Fleet Round 2 — Maritime Vessel Activity Classification (Rank 83 | 0.3919 LB)

18-class maritime vessel activity classification under severe cross-sea domain shift (**Arabian Sea** training set to **Bay of Bengal** test set), developed and trained end-to-end locally on a single NVIDIA RTX 4050 laptop GPU.

## Final Standing
* **Public Leaderboard:** `0.3919` Macro-F1 (**Rank 83**)
* **Final Pipeline:** `run_v21_final_apex.py` (Zero-Transformer 15-model 373-feature pool + Saerens EM prior alignment + OOF-gated Surgical Pro v7)

## Core Engineering Highlights
* **373 AIS, Radio & Partner-Graph Features:** Terrestrial vs. satellite receiver physics (`rssi` residual vs. shore distance, `T_far80` isolating `gps_spoofing`), hull dimension and draught discontinuities (`dim_jump`, `dra_jmax` isolating `identity_swap`), destination-bearing alignment, `hdg_cog` quantiles, ROT sign-flip rate, day/night speed deltas, port-kind fractions, and leak-free partner-graph features.
* **Cross-Sea Validation & Domain Adaptation:** Strict 5-fold spatial `GroupKFold`, high-confidence Bay of Bengal consensus pseudo-labeling across test and unlabelled vessels, and Saerens EM prior alignment.
* **Zero-Transformer Discovery:** Empirical CV-vs-LB diagnostics showed sequence Transformers drifted across seas (`-0.0043` LB at 40% weight, `-0.0016` at 15% weight). Moving to a Zero-Transformer low-DOF ensemble (LightGBM, XGBoost CUDA, CatBoost GPU, Top-185 ExtraTrees, 3-Cluster Hierarchical Specialists, 18-class Binary OvR, and `v11_NN`) pushed LB from `0.3895` to `0.3919`.
* **OOF-Gated Post-Processing:** Every heuristic override was verified on OOF before test application, automatically disabling rules that failed OOF precision checks.

## Score Progression

| Stage | Key Scripts | Public LB |
| :--- | :--- | :---: |
| Baseline Anchor (`s10`) | `starter_notebook.ipynb`, `Untitled2.ipynb`, `submission_05_code.py`, `SUBMISSION 6 CODE.py`, `code for 7.txt`, `run_v8_breakthrough.py`, `run_v10_final_master.py` | `0.3826` |
| Domain Alignment (`v11`–`v14`) | `run_v11_seq_nn.py`, `run_v11_unlock_calib.py`, `run_v12_grandmaster_final.py`, `run_v13_surgical_fusion.py`, `run_v14_surgical_pro.py` | `0.3899` |
| Transformer & TabM Ablations (`v15`) | `run_v15a_gpu_transformer_bob.py`, `run_v15b_catboost_xgb_ovr_final.py`, `run_v15c_gpu_plr_tabm.py`, `run_v15d_15model_superpool.py` | `0.3856` |
| Raw Parquet Forensics + GPU Titan (`v16`) | `run_v16_autopsy.py`, `run_v16_crack_the_dataset.py`, `run_v16_deep_diag.py`, `run_v16_goldmine_scan.py`, `run_v16_noise_xray.py`, `run_v16_smoking_gun.py`, `run_v16_titan_gpu.py` | `0.3911` |
| 373-Feature Zero-Transformer Apex (`v17`–`v21`) | `run_v17_master_gpu.py`, `run_v18_final_push_gpu.py`, `run_v18b_clean_gd.py`, `run_v19_final_diag.py`, `run_v19_final_master.py`, `run_v20_final_gpu.py`, `run_final_slot_xray.py`, `run_v21_final_apex.py` | **`0.3919`** |

## Reproduction
1. Place the official competition dataset files inside `D:\ml project round 2` (or update `DATA` in the scripts to your dataset path).
2. Install dependencies:
   ```bash
   pip install numpy pandas pyarrow scipy scikit-learn lightgbm xgboost catboost torch
   ```
3. Run the core feature and model stages (`run_v10_final_master.py` through `run_v20_final_gpu.py`), then generate the final submission:
   ```bash
   python run_v21_final_apex.py
   ```
