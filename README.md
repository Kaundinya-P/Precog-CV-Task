# Lazy Artist CNN — Project README


Report

- `report.pdf` — Full project report summarizing experiments, methods, results, and implementation details (figures, tables, and interpretations).

Repository structure

- `task0_coloured_mnist.ipynb` — dataset generation and visualization for ColouredMNIST.
- `task1_cheater.ipynb` — trains/evaluates the "lazy" model that often uses color shortcuts.
- `task2_prober.ipynb` — probing analyses for shortcut features.
- `task3_gradcam.ipynb` — Grad-CAM visualizations.
- `task4_intervention_method1.ipynb` & `task4_intervention_method2.ipynb` — interventions and robust training variants.
- `task5_adversarial.ipynb` — targeted PGD adversarial attacks and minimum epsilon search.
- `task6_sparse.ipynb` — sparse autoencoder decomposition of activations and feature interventions.

Directories & files

- `data/MNIST/raw/` — raw MNIST files used by the dataset loader.
- `data/test_images/` — sample images used in notebooks.
- `datasets/coloured_mnist.py` — dataset helper that creates coloured MNIST with bias.
- `models/simple_cnn.py` — small CNN architecture used across notebooks.
- `models/*.pth` — pre-trained model weights (e.g. `simple_cnn.pth`, `robust_cnn_method1.pth`).
- `utils.py` — shared helper functions (if present).

Key scripts / notebooks (quick guide)

- Start by running `task0_coloured_mnist.ipynb` to understand the dataset.
- Train or load the lazy model in `task1_cheater.ipynb` (or use provided `models/simple_cnn.pth`).
- Use `task3_gradcam.ipynb` to visualize which image regions the models use.
- Run `task5_adversarial.ipynb` to compare adversarial vulnerability between lazy and robust models.
- Use `task6_sparse.ipynb` to decompose activations with a Sparse Autoencoder and perform interventions.

Dependencies

Primary libraries used in the notebooks:

- Python 3.8+
- torch (PyTorch) — tensors, models, training
- torchvision (optional, for datasets/transforms if used)
- numpy
- matplotlib
- seaborn
- scikit-learn (PCA, KMeans)
- jupyterlab or notebook

Recommended pip install

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision numpy matplotlib seaborn scikit-learn jupyterlab
```

(If you have a GPU, install the appropriate `torch` wheel for CUDA from https://pytorch.org.)

Running the notebooks

- Launch Jupyter Lab and open the notebooks:

```bash
jupyter lab
```

- Run cells in order within each notebook. Large operations (training SAE, running many PGD attacks, or extracting activations for the whole dataset) can take significant time — consider reducing batch sizes or number of steps for quick experiments.

Notes on the approach

- ColouredMNIST: colours are injected as strong correlated features (a bias). This allows the study of shortcut learning.
- Lazy vs Robust models: `simple_cnn.pth` is a cheater model that often relies on color; robust checkpoints were trained with interventions or methods that reduce color dependence.
- Targeted PGD: `task5_adversarial.ipynb` implements a targeted PGD (L_inf) attack that minimizes cross-entropy toward a chosen target label, with projection into the epsilon ball and optional random start. `find_min_epsilon` performs a binary search to estimate the minimum epsilon required to force the target class.
- Sparse Autoencoder (SAE): `task6_sparse.ipynb` trains an overcomplete SAE on activations to extract sparse, interpretable features. Interventions decode modified features back into activation space and replace layer outputs via hooks to test causal effects on predictions.




