# CS495 — Introduction to Deep Learning

Coursework for **CS495: Introduction to Deep Learning** at the Illinois Institute of Technology.
Each assignment implements a neural network architecture from the ground up and trains it to a
target benchmark. Models are built primarily in **PyTorch** (HW2/HW3) and **scikit-learn** (HW1).

## Contents

| Folder | Project | Architecture | Result |
|--------|---------|--------------|--------|
| [`HW1/`](HW1) | MLP wine-quality classification | Multi-layer perceptron | 48-model architecture sweep + 4-fold `GridSearchCV` → **81.2%** test accuracy |
| [`HW2/`](HW2) | Image classification | Convolutional neural networks | **MNIST 98.87%**, **CIFAR-10 83.82%** test accuracy |
| [`HW3/`](HW3) | Sentiment analysis | Recurrent LSTM + GloVe embeddings | Stanford Sentiment Treebank, exceeds 60% benchmark |
| [`Term_Project/`](Term_Project) | Bank deposit prediction | End-to-end DL pipeline | Binary classification with EDA, baselines, NN, and analysis |
| [`CourseStudyNotes/`](CourseStudyNotes) | Deep learning fundamentals | — | Study notes |

## Highlights

- **HW1 — MLP Architecture Sweep:** trained every combination of `[logistic, relu, tanh] × [2–5 layers] × [2–8 neurons]`
  (48 models), ranked by misclassification error, then tuned with `GridSearchCV`. Best model: `tanh`, five hidden layers of 6.
- **HW2 — CNNs:** designed convolutional networks for MNIST handwritten digits and the harder CIFAR-10 object
  dataset, with normalization and data augmentation.
- **HW3 — RNN:** implemented an LSTM sentiment classifier from scratch using pre-trained GloVe word embeddings.

## Running

Each assignment is a self-contained Jupyter notebook. Datasets (MNIST, CIFAR-10, SST) are downloaded
automatically by `torchvision` / `torchtext` on first run and are intentionally excluded from version control.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
jupyter notebook
```

> 🔗 Interactive demos of these networks are featured in my [portfolio](https://github.com/RosieBee17).
