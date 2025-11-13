# Deep Learning Project

This repository contains a deep learning workflow using **PyTorch** and **PyTorch Geometric**, including data loading, preprocessing, visualization, dimensionality reduction, graph preparation, and training a GraphSAGE-based neural network model.

## Contents

* **Deep Learning Project.ipynb**

  * Installs and imports required libraries
  * Loads dataset from JSON/NumPy files
  * Preprocesses feature matrices and labels
  * Computes cosine similarity graphs
  * Applies PCA for dimensionality reduction
  * Builds graph objects with `torch_geometric`
  * Trains a GraphSAGE model for node classification
  * Evaluates accuracy, loss, and produces a classification report

## Technologies Used

* Python 3
* NumPy
* SciPy
* Scikit-learn
* PyTorch
* PyTorch Geometric (torch_geometric)
* Matplotlib

## Problem Description

The notebook loads a dataset of samples with high-dimensional features and class labels. The workflow includes:

### 1. **Feature Processing**

* Feature matrix `X` is normalized and optionally transformed using **PCA**.
* Cosine similarity is used to construct graph edges.

### 2. **Graph Construction**

* A graph is created with:

  * `x` → node feature matrix
  * `edge_index` → edges derived from similarity
  * `y` → node labels
  * Train/val/test masks using `RandomNodeSplit`

### 3. **Model**

A **GraphSAGE** model with the following layers:

* SAGEConv (hidden layer)
* Activation functions (ReLU)
* Output layer for multi-class classification

### 4. **Training Objective**

```
Loss = CrossEntropyLoss(predictions, labels)
Optimizer = Adam
```

### 5. **Evaluation Metrics**

* Accuracy
* Log loss
* Full classification report

## Running the Notebook

Install needed libraries:

```
pip install torch torch_geometric numpy scipy scikit-learn matplotlib
```

Run the notebook:

```
jupyter notebook
```

## Output

* PCA projections
* Cosine similarity graphs
* GraphSAGE training curves
* Final metrics (accuracy, log-loss)
* Classification report

## Extensions

* Try different GNN models (GCN, GAT, Graph Transformer)
* Replace cosine graph with k-NN or learned adjacency
* Add hyperparameter tuning
* Visualize embeddings using t-SNE or UMAP

## License

MIT License
