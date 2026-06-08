# Text-to-Vision Embedding Translator 🚀

[![Kaggle](https://img.shields.io/badge/Kaggle-Competition-blue.svg)](https://www.kaggle.com/)

This repository contains the solution for a Kaggle competition aimed at mapping text embeddings to an image latent space. The pipeline achieved an outstanding performance (indicated by a 0.869 score) using a **Residual MLP architecture**, **Model Ensembling (Bagging)**, and **Test-Time Augmentation (MC Dropout)**.

## 📖 Competition Overview
The objective is to build a robust translator/adapter that maps text embeddings (from a pre-trained text encoder) into the target vision latent space of a pre-trained VAE. 

- **Task**: Learn a mapping from text-encoder space (1024-dimensional) $\rightarrow$ VAE latent space (1536-dimensional).
- **Evaluation Metric**: **Mean Reciprocal Rank (MRR)**. Submissions are evaluated by ranking gallery vectors by similarity against the predicted embeddings.
- **Deliverable**: A CSV file containing predicted JSON array embeddings for each test sample.

## 🧠 Solution Architecture

### 1. Model: `ResMLPTranslator`
A custom Multi-Layer Perceptron enhanced with residual connections.
- **Layers**: Configurable number of Residual Blocks (typically 3-4) containing Linear layers, Layer Normalization, and Dropout.
- **Activation**: GELU (Gaussian Error Linear Unit).
- **Objective Function**: Symmetric/Bidirectional Cross-Entropy (Contrastive Loss) computed on L2-normalized embeddings, scaled by a `temperature` parameter. Label smoothing (0.1) is applied to improve generalization.

### 2. Robust Validation Strategy
- **Leakage-Free Split**: Uses a custom image-based splitting strategy to ensure that multiple captions corresponding to the same unique image do not bleed across both the training and validation sets.

### 3. Ensembling & Bagging
An ensemble of 5 distinct models is trained to maximize retrieval performance:
- **Bagging**: Each model is trained on a randomly sampled 80% subset of the data.
- **Hyperparameter Diversity**: Slight variations in `num_layers`, `dropout` rates, `learning rates`, and `temperature` are injected across the 5 models to ensure diversity.
- **Seed Randomization**: Different initialization seeds are used for each run.

### 4. Inference & Test-Time Augmentation (TTA)
- **Monte Carlo (MC) Dropout**: During prediction, Dropout layers remain active. The network runs multiple forward passes (e.g., 5 samples per model) for the same test input. The predictions are averaged both across the MC passes and across the ensemble models, resulting in highly stable and accurate embeddings.

## 🚀 How to Run

1. **Prerequisites**: Ensure you have downloaded the competition dataset (`train.npz`, `captions.txt`, `test.clean.npz`).
2. **Setup Paths**: Update the data paths inside the `main()` function of the notebook to match your local or Kaggle environment.
   - `TRAIN_NPZ`
   - `CAPTIONS_TXT`
   - `TEST_NPZ`
3. **Execution**: Run the Jupyter Notebook. The pipeline will automatically:
   - Clone necessary utility modules.
   - Train the 5 individual models and save their states (`ensemble_model_X.pth`).
   - Evaluate the full ensemble on the validation set.
   - Apply MC Dropout TTA on the test set and generate the final `submission_ensemble_TTA.csv`.

## 📦 Dependencies
- Python 3.x
- `torch` (PyTorch)
- `numpy`, `pandas`
- `matplotlib`, `tqdm`
- Custom `challenge` source module (automatically fetched from GitHub in the first cell).

---
*Note: If models are already trained, you can skip the training cells and directly execute the final cell (`main_predict_with_tta2()`) to load weights and generate predictions.*
