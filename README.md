# 🌿 Sustainable Skin Condition Classification (L'Oréal Hackathon)

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/Transformers-4.0+-yellow)](https://huggingface.co/)
[![CodeCarbon](https://img.shields.io/badge/Sustainability-CodeCarbon-green)](https://codecarbon.io/)

## 📖 Project Overview
Developed during the **L'Oréal Skin Condition Classification Hackathon**, this project tackles a multi-label text classification problem: identifying 33 distinct skin conditions based on beauty product descriptions.

The core challenge was not just **Accuracy**, but **Sustainability**. We engineered a model that optimizes the balance between prediction performance, model size, and resource efficiency.

## ⚙️ Data Engineering Strategy
To ensure model robustness on the provided dataset (6,240 samples), we implemented a rigorous preprocessing pipeline:
* **Noise Reduction (Pruning):** We removed samples containing over 20 labels to eliminate noise and help the model focus on meaningful patterns.
* **Handling Imbalance:** * **Oversampling:** Applied to rare labels to ensure fair representation.
    * **Dynamic Class Weights:** Implemented during training to penalize the model more for missing minority classes.
* **Text Preprocessing:** Custom cleaning functions to standardize product descriptions.

## 💡 The Architecture: Distillation & Quantization
We adopted a **Teacher-Student architecture** to compress a massive Transformer into a deployment-ready artifact.

### 1. The Teacher: `RoBERTa-large` 👨‍🏫
* **Specs:** 355M Parameters | 1.32 GB Size.
* **Training:** 25 Epochs with Focal Loss and Threshold Optimization.
* **Performance:** High accuracy but high latency and carbon footprint.

### 2. The Student: `DistilRoBERTa-base` 🎓
* **Specs:** 82M Parameters | 190 MB Size (Post-Quantization).
* **Knowledge Transfer:** The student learned from the teacher's "soft knowledge" (logits) using a temperature of `3.0` and alpha of `0.9`.
* **Optimization:** * **Dynamic Quantization:** Converted model weights to **INT8** format for CPU optimization.
    * **Result:** A lightweight model capable of real-time inference.

## 📊 Key Results
We achieved an **86% reduction in size** and **~90% faster training** while retaining near-identical performance.

| Metric | Teacher (RoBERTa-large) | Student (DistilRoBERTa + Quantized) | Impact 🚀 |
| :--- | :--- | :--- | :--- |
| **Model Size** | 1.32 GB | **190 MB** | **86% Size Reduction** 📉 |
| **CO2 Emissions** | 0.031 kg | **0.001 kg** | **96.5% Less Carbon** 🌿 |
| **Training Time** | High | Low | **89.8% Faster** ⚡ |
| **Weighted F1** | 78.17% | **76.26%** | **97.6% Retention** ✅ |
| **Jaccard Index** | 55.79% | **52.63%** | Competitive Overlap |

## ⚠️ Data Confidentiality
The dataset provided by L'Oréal is confidential and is not included in this repository. These notebooks demonstrate the training pipeline, distillation logic, and evaluation metrics using the provided data structure.

## 👥 Team
* **Vighnesh Shetty**
* Kirti Yadav
* Vishwas Tiwari
* Shubham Shirsekar
* Nandita Rao
* *Mentored by Dr. Tianyuan ZHANG (KEDGE Business School)*
