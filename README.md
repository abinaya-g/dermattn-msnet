# DermAttn-MSNet

Code, partition files and results for "DermAttn MSNet: A Multi-Scale Channel Spatial Attention Network for Seven-Class Dermoscopic Skin Lesion Classification".

- `code/train_all_experiments.py` – full pipeline (PyTorch + timm): lesion-level split check, six imbalance strategies, ablations, baselines, five-fold check, BCN20000 external test, duplicate audit, Grad-CAM, latency.
- `code/analyze.py`, `analyze2.py`, `make_figures.py` – metrics, lesion-level bootstrap, calibration, figures.
- `data/ham_split.csv` – partition (train/val/test) of every HAM10000 image; `data/external.csv` – BCN20000 images used for external testing.
- `dermattn_msnet_seed42.pt` – trained weights (seed 42). `environment.json`, `pip_freeze.txt` – software versions.
- `results/` – result tables and per-run JSON files.

Datasets: HAM10000 (kaggle: kmader/skin-cancer-mnist-ham10000), ISIC 2019 (kaggle: andrewmvd/isic-2019), HAM10000 lesion masks (kaggle: tschandl/ham10000-lesion-segmentations).
Seeds: 42, 1, 2. The model is a research baseline and is not for clinical use.
