# Data-efficient deep learning with coresets

Experiments on **training deep networks on small, well-chosen subsets of data** (coresets) to cut compute without losing accuracy. This was part of my research at IIIT Delhi that led to an ICML 2025 paper on coresets.

## Contents
| Folder | What it does |
|---|---|
| `seq_coreset/` | Coreset-based training for **ResNet-18 on CIFAR-10**: selecting coresets during training, plus plots and a momentum comparison (`main_coreset.py`, `main_coreset_plots.py`, `main_momentum_comp.py`) |
| `crest+/` | Reproduction and extensions of **CREST** (*Towards Sustainable Learning: Coresets for Data-efficient Deep Learning*, ICML 2023), which picks mini-batch coresets for SGD |
| `cv_coresets/` | Coreset experiments on **N-MNIST** (event-based vision data) |
| `hangman/` | Separate side project: neural hangman solvers (DNN, LSTM, GRU, transformer variants) |

## Run
```bash
cd seq_coreset && python main_coreset.py      # see the script arguments for the dataset and coreset size
```

## References
- Yang, Kang & Mirzasoleiman, *Towards Sustainable Learning: Coresets for Data-efficient Deep Learning*, ICML 2023
- Mirzasoleiman, Bilmes & Leskovec, *Coresets for Data-efficient Training of Machine Learning Models*, ICML 2020
