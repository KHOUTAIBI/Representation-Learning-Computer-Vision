# Representation Learning & Computer Vision

> A collection of notebook-based projects on **representation learning**, **computer vision**, and **modern deep learning methods**, covering topics such as **self-supervised learning**, **contrastive learning**, **domain adaptation**, **Vision Transformers**, **generative token-based models**, **adversarial robustness**, and **interpretability for medical imaging**.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Structure](#2-repository-structure)
3. [Repository Contents](#3-repository-contents)
   - 3.1 [Contrastive Learning](#31-contrastive-learning)
   - 3.2 [Domain Adaptation](#32-domain-adaptation)
   - 3.3 [Explainability in Histopathology](#33-explainability-in-histopathology)
   - 3.4 [Intriguing Properties of Neural Networks](#34-intriguing-properties-of-neural-networks)
   - 3.5 [Masked Autoencoders / MaskGIT](#35-masked-autoencoders--maskgit)
   - 3.6 [Self-Supervised Learning via Rotation Prediction](#36-self-supervised-learning-via-rotation-prediction)
   - 3.7 [Vision Transformers](#37-vision-transformers)
4. [Technical Themes](#4-technical-themes)
5. [Installation & Usage](#5-installation--usage)
6. [Notes](#6-notes)

---

## 1. Project Overview

This repository gathers a set of practical notebooks developed around core topics in **representation learning** and **computer vision**.  
The projects are primarily educational and research-oriented, with each subdirectory focusing on one major paradigm or family of methods.

The overall scope includes:

- **self-supervised representation learning**,
- **contrastive learning**,
- **unsupervised domain adaptation**,
- **transformer-based vision models**,
- **tokenized generative modeling**,
- **adversarial robustness and representation analysis**,
- **medical-image interpretability**.

The repository is organized as a collection of focused notebooks rather than as a single software package. Each folder corresponds to a specific topic, lab, or report.

---

## 2. Repository Structure

```text
Representation-Learning-Computer-Vision/
├── ContrastiveLearning/             # SimCLR-style contrastive pretraining notebook
├── DomainAdaptation/                # Unsupervised domain adaptation on digit datasets
├── ExplainbailityHispathology/      # Interpretability experiments for medical / histopathology data
├── IntriguingPropertiesOfNN/        # Adversarial examples and representation-space analysis
├── MaskedAE/                        # MaskGIT / VQ-VAE-style masked generative modeling
├── SelfSupervisedLearning/          # Rotation-prediction self-supervised learning
└── ViT/                             # Vision Transformer implementation in PyTorch
```

Each directory contains a main notebook dedicated to one topic.

---

## 3. Repository Contents

### 3.1 Contrastive Learning

**Folder:** `ContrastiveLearning/`  
**Notebook:** `SelfSupervised_Contrastive_students.ipynb`

This notebook focuses on **contrastive pretraining**, explicitly introducing the **SimCLR** framework.

Main ideas covered:

- construction of positive pairs through **data augmentation**,
- learning visual representations by pulling together augmented views of the same image,
- importance of augmentation design in contrastive learning,
- downstream representation quality evaluation.

The notebook uses PyTorch-based data pipelines and discusses the role of:

- crop-and-resize,
- color distortion,
- multiple augmented views,
- representation learning without labels.

This part of the repository is centered on the modern contrastive-learning paradigm: learn features first, then reuse them for downstream tasks.

---

### 3.2 Domain Adaptation

**Folder:** `DomainAdaptation/`  
**Notebook:** `TP_DomainAdaptation_Iliass_Khoutaibi.ipynb`

This notebook studies **unsupervised domain adaptation**, using digit datasets such as:

- **MNIST**,
- **SVHN**,
- **USPS**.

The practical work is framed under a **covariate shift** assumption: the source and target domains differ in their marginal input distributions, while the label semantics remain shared.

Main themes include:

- cross-domain transfer between visually different datasets,
- aligning feature spaces across domains,
- comparing source and target representations,
- dimensionality reduction and visualization tools such as **t-SNE** and **UMAP**,
- implementation of a method inspired by **subspace alignment**.

This section is particularly relevant for understanding how learned representations can be transferred from one visual domain to another without target labels.

---

### 3.3 Explainability in Histopathology

**Folder:** `ExplainbailityHispathology/`  
**Notebook:** `Interp_MedMNIST_Iliass_Khoutaibi.ipynb`

This directory is devoted to **interpretability / explainability** in a medical-imaging setting, with the notebook name indicating a focus on **MedMNIST** and histopathology-related analysis.

Given the repository structure, this section appears to explore:

- visual interpretation of learned predictions,
- analysis of model behavior on medical images,
- explainability tools for classification outputs,
- interpretability in a biomedical or histopathological context.

This part complements the more representation-focused notebooks by emphasizing not just predictive performance, but also **understanding what the model attends to and why**.

---

### 3.4 Intriguing Properties of Neural Networks

**Folder:** `IntriguingPropertiesOfNN/`  
**Notebook:** `IntriguingProperties_Iliass_Khoutaibi.ipynb`

This notebook is centered on **adversarial examples** and explicitly references the classic work *Intriguing Properties of Neural Networks*.

Main themes include:

- generation of adversarial examples,
- analysis of smoothness and geometry in representation spaces,
- behavior of classifiers under small perturbations,
- study of model vulnerabilities on **MNIST**,
- representation-space blind spots.

This section is useful for understanding how highly accurate neural networks can still be fragile, and how adversarial perturbations reveal non-trivial geometric properties of learned feature spaces.

---

### 3.5 Masked Autoencoders / MaskGIT

**Folder:** `MaskedAE/`  
**Notebook:** `Lab_RL_AEMaskGIT_Iliass_Khoutaibi.ipynb`

This notebook focuses on implementing a **MaskGIT autoencoder** in PyTorch, with an explicit objective of exploring:

- **VQ-VAE-style tokenized representations**,
- **MaskGIT**,
- generative modeling on discrete latent spaces.

The notebook is applied to **MNIST**, making it a practical introduction to token-based generative pipelines.

Main ideas include:

- learning compact discrete codes,
- reconstructing images from latent token representations,
- masked prediction as a generative modeling strategy,
- understanding the connection between autoencoding and transformer-based generation.

This part bridges representation learning and generative modeling by working in a discrete latent space rather than directly in pixel space.

---

### 3.6 Self-Supervised Learning via Rotation Prediction

**Folder:** `SelfSupervisedLearning/`  
**Notebook:** `SelfSupervised_Rotation_students.ipynb`

This notebook explores a classical form of **self-supervised learning**: predicting the geometric transformation applied to an image.

It explicitly follows the rotation-prediction setup in which the model predicts whether an image has been rotated by:

- 0°,
- 90°,
- 180°,
- or 270°.

The experiments use the **STL-10** dataset and focus on:

- using unlabeled data for feature learning,
- representation learning through pretext tasks,
- augmentation-aware training,
- transferability of learned features.

This project provides a strong conceptual counterpart to the contrastive-learning notebook: instead of learning through pairwise similarity, it learns through a structured self-supervised signal.

---

### 3.7 Vision Transformers

**Folder:** `ViT/`  
**Notebook:** `Lab_RL_ViT_Iliass_Khoutaibi.ipynb`

This notebook implements a **Vision Transformer (ViT)** in PyTorch for image classification on **CIFAR-10**.

Core topics include:

- image-to-patch tokenization,
- transformer encoders for vision,
- patch embeddings,
- attention-based image recognition,
- implementation details using PyTorch and `einops`.

This section is especially useful for understanding how transformer architectures are adapted from sequence modeling to image classification, and how patch-based processing replaces the convolutional inductive bias of CNNs.

---

## 4. Technical Themes

Across its different notebooks, the repository covers a coherent set of modern machine-learning themes:

### Representation learning
Learning reusable visual features without relying entirely on dense supervision.

### Self-supervision
Using artificial tasks such as rotation prediction or contrastive pairing to learn features from unlabeled data.

### Transfer and adaptation
Handling domain shift and transferring representations across datasets with different visual statistics.

### Transformer-based vision
Studying patch-based architectures and attention mechanisms for image understanding.

### Generative latent modeling
Exploring discrete latent representations and masked generative prediction.

### Robustness and interpretability
Understanding where neural models fail, how they can be fooled, and how to interpret their decisions.

---

## 5. Installation & Usage

### Clone the repository

```bash
git clone https://github.com/KHOUTAIBI/Representation-Learning-Computer-Vision.git
cd Representation-Learning-Computer-Vision
```

### Install common dependencies

A typical environment for the notebooks would include:

```bash
pip install numpy scipy matplotlib seaborn scikit-learn jupyter torch torchvision tqdm einops umap-learn
```

Depending on the notebook, some additional packages may be required.

### Launch Jupyter

```bash
jupyter notebook
```

Then open the notebook of interest inside its corresponding folder.

---

## 6. Notes

- The repository is **not structured as a single unified Python package**; it is organized as a set of topic-specific notebooks.
- Each folder is relatively self-contained and can be explored independently.
- Some notebooks are written as coursework / lab reports, while others are more exploratory and research-oriented.
- The repository is best read as a **portfolio of implementations and experiments** in representation learning and computer vision.

