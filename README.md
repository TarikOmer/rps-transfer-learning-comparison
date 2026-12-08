# Lab Assignment 3 – Comparative Evaluation of Four Pretrained CNNs (Rock-Paper-Scissors)

**Tarik Omer** (UID 56922)

This lab uses transfer learning to compare **VGG16, ResNet50, MobileNetV2 and EfficientNetB0**. Each model comes from Keras Applications with ImageNet weights and `include_top=False`, and gets a new 3-class head. Every model was trained the same way: 15 epochs of feature extraction at lr 1e-4, then 8 epochs of fine-tuning at lr 1e-5. All four used the same split, augmentation and seed (42).

**Open in Colab:** https://colab.research.google.com/github/TarikOmer/rps-transfer-learning-comparison/blob/main/Lab3_Transfer_Learning_RPS.ipynb

## Final test results (official 372-image test split)
| Model | Accuracy | Macro P | Macro R | Macro F1 | ROC-AUC (macro OvR) | Params | Size (MB) | Inference (ms/image) |
|---|---|---|---|---|---|---|---|---|
| VGG16 | 0.8468 | 0.8950 | 0.8468 | 0.8382 | 0.9999 | 14,716,227 | 115.6 | 4.10 |
| **ResNet50** | **0.9516** | **0.9558** | **0.9516** | **0.9508** | 0.9957 | 23,593,859 | 214.7 | 2.26 |
| MobileNetV2 | 0.8656 | 0.9042 | 0.8656 | 0.8599 | 1.0000 | 2,261,827 | 23.0 | 0.81 |
| EfficientNetB0 | 0.9462 | 0.9511 | 0.9462 | 0.9452 | 1.0000 | 4,053,414 | 42.2 | 0.96 |

Environment: Google Colab, Tesla T4 GPU, Python 3.13.16, TensorFlow 2.21.0, Keras 3.15.1, TFDS 4.9.10.
Recommendation: **EfficientNetB0** gives the best balance of accuracy, size and speed. ResNet50 is the most accurate.

## Files
| Path | Content |
|---|---|
| `Lab3_Transfer_Learning_RPS.ipynb` | Full implementation, executed with outputs (Tasks 1–6 and the demo) |
| `results/results_all_metrics.xlsx` | Tables 1–4, comparative table, FE vs FT, environment |
| `results/*.csv` | The same tables as CSV, plus demo predictions |
| `figures/` | Figures 1–5 (curves, accuracy/F1, confusion matrices, size/speed) and the demo |

The model checkpoints (8 `.keras` files) are produced by the last notebook cell as `lab3_checkpoints.zip`.

## Dataset
Rock-Paper-Scissors by Laurence Moroney, from TensorFlow Datasets (CC BY 2.0): https://www.tensorflow.org/datasets/catalog/rock_paper_scissors
