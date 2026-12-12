# Fashion-MNIST CNN Classification

A reproducible PyTorch project comparing two CNNs on Fashion-MNIST.

<<<<<<< HEAD
## Student Information
Name: Tamang Nischala
Student Id: 2024891095
Course: Computer Vision

=======
>>>>>>> 0531e8a38af595cb4b44dcd89a0f6ca0999d07e4
## Research question
Does adding one convolutional block improve Fashion-MNIST classification when the data split, preprocessing, optimizer, learning rate, batch size, epochs, and evaluation procedure are held constant?

## Experimental design
- **Baseline:** two convolutional blocks.
- **Modified:** three convolutional blocks (the single main architecture change).
- Both models use the same deterministic training/validation split from the official training set.
- The official Fashion-MNIST test set is loaded separately and is evaluated only after model selection/training is complete. Do not use it to tune hyperparameters.
<<<<<<< HEAD
- Both models use the same training settings, random seed, deterministic split, and deterministic minibatch order. The added block changes parameter count and representational depth; report parameter counts as context.
=======
- Both models use the same training settings and random seed. The added block changes parameter count and representational depth; report parameter counts as context.
>>>>>>> 0531e8a38af595cb4b44dcd89a0f6ca0999d07e4

## Quick start

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python -m src.train --model both --epochs 10
python -m src.evaluate --model both
python -m src.predict --image path/to/28x28-image.png --model baseline
```

The first run downloads Fashion-MNIST from the official torchvision dataset mirror into `data/raw/`.

## Important commands

Train both models:
```bash
python -m src.train --model both --epochs 10 --batch-size 128 --seed 42
```

Train one model:
```bash
python -m src.train --model baseline --epochs 10
python -m src.train --model modified --epochs 10
```

Evaluate on the **official test set** after training:
```bash
python -m src.evaluate --model both
```

<<<<<<< HEAD
Save a sample grid showing all ten categories:
```bash
python -m src.dataset_samples
```

=======
>>>>>>> 0531e8a38af595cb4b44dcd89a0f6ca0999d07e4
Generate learned filters and feature maps:
```bash
python -m src.visualize --model both
```

## Project structure

- `src/dataset.py`: Fashion-MNIST download and deterministic split.
- `src/preprocess.py`: preprocessing and data-loader creation.
- `src/cnn_components.py`: reusable convolutional block.
- `src/model_baseline.py`: two-block baseline CNN.
- `src/model_modified.py`: three-block CNN.
- `src/train.py`: reproducible training loop and checkpoints.
- `src/evaluate.py`: official test evaluation, reports, confusion matrices, errors.
- `src/predict.py`: prediction for a local grayscale image.
- `src/visualize.py`: first-layer filters and intermediate feature maps.
- `notebooks/`: learning and experiment notebooks.
- `results/`: generated figures, reports, and CSV metrics.
- `models/`: generated `.pth` checkpoints.

## Outputs
Training creates:
- `models/baseline_model.pth`
- `models/modified_model.pth`
- `results/training_curves.png`
- `results/experiments.csv`

Evaluation and visualization create the remaining result images and reports.

## Dataset classes
0 T-shirt/top, 1 Trouser, 2 Pullover, 3 Dress, 4 Coat, 5 Sandal, 6 Shirt, 7 Sneaker, 8 Bag, 9 Ankle boot.

## Reproducibility notes
The default validation split is 10% of the official training set, selected with a fixed seed. The official test set is never included in training or validation. For a fair comparison, do not change the split or training hyperparameters between models.

## GitHub
Create a repository named `fashion-mnist-classification`, then:

```bash
git init
git add .
git commit -m "Initial project structure and CNN implementation"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/fashion-mnist-classification.git
git push -u origin main
```

Add your professor through GitHub repository **Settings → Collaborators**. Commit regularly as you complete each milestone.

## Limitations
The project does not include trained weights. Run the training command to create `.pth` files. Results are not fabricated; all graphs and metrics are generated from your actual runs.
<<<<<<< HEAD


See [NEXT_STEPS.md](NEXT_STEPS.md) for the final run order, generated artifacts, GitHub collaboration instructions, and demo explanation.
=======
>>>>>>> 0531e8a38af595cb4b44dcd89a0f6ca0999d07e4
