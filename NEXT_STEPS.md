# Project completion checklist

## Professor's requirements
- [x] Official test set remains separate from training and validation.
- [x] Deterministic 90/10 validation split is made from the official 60,000-image training set.
- [x] Both CNNs use the same preprocessing, split, seed, minibatch order, optimizer, learning rate, batch size, and epoch count.
- [x] Only one main architecture factor changes: modified model adds one convolutional block.
- [x] Evaluation reports class accuracy, most-confused pairs, classification reports, confusion matrices, and misclassified examples.
- [x] Visualization script creates learned filters and intermediate feature maps.
- [ ] Run training and generate both real `.pth` checkpoints.
- [ ] Run final official test evaluation after model development is finished.
- [ ] Generate visualization images and interpret the real output.
- [ ] Write the final report using actual results (no invented metrics).
- [ ] Push project to GitHub and invite professor as collaborator.

## Run these commands from the project root (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train --model both --epochs 10 --batch-size 128 --lr 0.001 --seed 42
python -m src.evaluate --model both
python -m src.visualize --model both
```
If you already trained before applying this update, rerun training so the minibatch order is identical between models and the best validation checkpoint is saved. Do not use official test metrics to tune hyperparameters.

## Expected generated artifacts
- `models/baseline_model.pth`, `models/modified_model.pth`
- `results/training_curves.png`, `results/experiments.csv`
- `results/confusion_matrices.png`
- `results/baseline_classification_report.txt`, `results/modified_classification_report.txt`
- `results/baseline_misclassified_examples.png`, `results/modified_misclassified_examples.png`
- `results/baseline_learned_filters.png`, `results/modified_learned_filters.png`
- `results/baseline_feature_maps_block_*.png`, `results/modified_feature_maps_block_*.png`
- `results/*_most_confused_pairs.csv`

## GitHub steps
1. Create a repository named `fashion-mnist-classification` (public or private). Do not initialize it with another README.
2. In this folder run:
   ```bash
   git init
   git add .
   git commit -m "Add reproducible Fashion-MNIST CNN project"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/fashion-mnist-classification.git
   git push -u origin main
   ```
3. On GitHub open **Settings → Collaborators** (or **Collaborators and teams**) → **Add people**. Search your professor's GitHub username/email and send the invitation.
4. Commit meaningful milestones regularly: training pipeline, results, visualizations, final report.

## Demonstration talking points
- The input is a 28×28 grayscale clothing image.
- A convolutional filter slides over the image and responds to local visual patterns.
- A feature map is the activation produced by one filter. Early layers often respond to simple edges/textures; deeper layers combine information into more complex patterns useful for classification.
- Do not assign a named semantic meaning to an individual channel unless the visualization supports it.
- In a confusion matrix, rows are actual categories and columns are predicted categories. Large off-diagonal values indicate frequent confusions.
