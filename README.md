# MLP

This project implements a simple **multilayer perceptron (MLP)** using **NumPy**.

The training process includes:

- **manual forward pass**
- **manual backward pass**
- **batch gradient descent**
- **L2 regularization**
- **gradient clipping**
- **gradient accumulation**

The dataset is generated directly from the function  $$ f(x_1, x_2, x_3, x_4) = (x_1^2,\; 3x_2,\; 5x_4 - x_3,\; 3)^T $$ after which the script trains the model, evaluates its performance, and saves the results.

## Prerequisites

- **Python 3.10+**

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py