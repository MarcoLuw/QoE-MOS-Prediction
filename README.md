# QoE MOS Prediction

Predicts the Mean Opinion Score (MOS) of YouTube video sessions on mobile networks from QoE influence factors, comparing six regression models: Linear Regression, Random Forest, XGBoost, KNN, Gradient Boosting and BiLSTM.

## Repository structure

- `QoE_MOS_all.ipynb`: main notebook to run (preprocessing, training of the 6 models, evaluation, feature importance of the best model).
- `data_exploration.ipynb`: findings and insights from the data exploration and analysis.
- `model_training/`: earlier per-model notebooks (Random Forest, XGBoost, KNN, and Linear Regression, Gradient Boosting and BiLSTM), kept for reference. They were combined into `QoE_MOS_all.ipynb`.
- `data_preprocessing.ipynb`: early version of the preprocessing steps, now included in the main notebook.

## Data

Poqemon QoE dataset: https://github.com/Lamyne/Poqemon-QoE-Dataset (downloaded automatically by the notebook).

## Setup

### Installation
**Google Colab:** open `QoE_MOS_all.ipynb` from GitHub in Colab. The first cell installs the missing package (`shap`).

**Linux** (Python 3.12+):

```bash
git clone https://github.com/MarcoLuw/QoE-MOS-Prediction.git
cd QoE-MOS-Prediction
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook QoE_MOS_all.ipynb
```

### Run the analysis: 
Run all cells of `QoE_MOS_all.ipynb`. In the configuration cell, 
- Set `RUN_SEARCH` to select the mode:
    - `False` (default): trains Random Forest, XGBoost, KNN, Gradient Boosting and BiLSTM with the saved best parameters.
    - `True`: reruns the full hyperparameter searches (2000 configurations, 5-fold CV), which can take hours.
- Set `SAVE_DIR` to change where results are saved (default: `ds_results/`).

## Output

Results are written to `ds_results/<timestamp>/` next to the notebook (`/content/ds_results/` on Colab). The folder can be changed with `SAVE_DIR` in the configuration cell. It contains the model comparison table (MAE, RMSE, R²), the best parameters (JSON), and the plots and feature importance of the best model.

On Colab this folder is deleted when the runtime resets. Download it, or mount Google Drive and set `SAVE_DIR` to a Drive path.

## Reproducibility

- Fixed seed (42) for the stratified 80/20 split, the searches and the 5-fold CV.
- The BiLSTM is trained with 5 seeds (42-46); the mean and standard deviation are reported.
- BiLSTM results may differ slightly across hardware and TensorFlow versions.