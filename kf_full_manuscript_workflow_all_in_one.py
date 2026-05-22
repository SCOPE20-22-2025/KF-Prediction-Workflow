
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Comprehensive PFAS KF prediction workflow
=========================================

This single script contains the full manuscript-style workflow in one file, including:

1. Data loading and preprocessing
2. Optional IQR-based screening on log10(KF + 1)
3. Model training for all models:
   - SVR
   - Random Forest (RF)
   - Gradient Boosting (GB)
   - XGBoost (XGB)
   - ANN / MLPRegressor
   - RNN / LSTM comparator
   - KNN
4. 70/15/15 train/validation/test workflow
5. 3-fold cross-validation
6. LOPO-PFAS grouped validation
7. LOAO grouped validation
8. Continuous-only Pearson heatmap
9. Categorical grouped-effect (eta-squared) plot
10. Observed vs predicted plots
11. Output tables (CSV) for manuscript / supplementary style reporting

IMPORTANT
---------
- Replace INPUT_CSV with the exact final curated modelling file if different from PFAS.csv.
- If your final manuscript used 238 harmonized rows rather than the current uploaded file,
  use that exact final file for final manuscript tables and figures.
- The RNN here is included as an exploratory nonlinear comparator for tabular inputs.
"""

import os
import math
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats

from sklearn.model_selection import train_test_split, KFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

from xgboost import XGBRegressor

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


# ---------------------------------------------------------------------
# USER SETTINGS
# ---------------------------------------------------------------------
INPUT_CSV = "/mnt/data/PFAS.csv"
OUT_DIR = "/mnt/data/kf_full_workflow_outputs"

# Screening
USE_LOG_IQR_SCREENING = False

# Splits
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE_WITHIN_DEV = 0.15 / 0.85  # overall validation ~ 15%

# Group-validation toggles
RUN_LOPO_PFAS = True
RUN_LOAO = True

# Models exactly collected in one place
MODEL_CONFIGS = {
    "SVR": {
        "type": "sklearn",
        "estimator": SVR(C=10, epsilon=0.1, gamma="scale", kernel="rbf"),
    },
    "RF": {
        "type": "sklearn",
        "estimator": RandomForestRegressor(
            n_estimators=800,
            min_samples_leaf=1,
            max_depth=None,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
    },
    "GB": {
        "type": "sklearn",
        "estimator": GradientBoostingRegressor(
            n_estimators=1200,
            learning_rate=0.03,
            max_depth=3,
            subsample=0.85,
            random_state=RANDOM_STATE
        ),
    },
    "XGB": {
        "type": "sklearn",
        "estimator": XGBRegressor(
            n_estimators=1200,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            objective="reg:squarederror",
            n_jobs=4,
            verbosity=0,
        ),
    },
    "ANN": {
        "type": "sklearn",
        "estimator": MLPRegressor(
            hidden_layer_sizes=(64, 32),
            learning_rate_init=0.001,
            alpha=1e-4,
            max_iter=1000,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
            random_state=RANDOM_STATE,
        ),
    },
    "KNN": {
        "type": "sklearn",
        "estimator": KNeighborsRegressor(
            n_neighbors=7,
            weights="distance",
            p=2
        ),
    },
    "RNN": {
        "type": "torch",
        "params": {
            "hidden_size": 32,
            "dense_size": 16,
            "learning_rate": 0.001,
            "batch_size": 16,
            "epochs": 1000,
            "patience": 30,
        },
    },
}


# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def rmse(y_true, y_pred):
    return math.sqrt(mean_squared_error(y_true, y_pred))

def metrics_dict(y_true, y_pred):
    return {
        "R2": r2_score(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
    }

def save_observed_predicted_plot(y_train, yhat_train, y_test, yhat_test, model_name, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=300)

    mn = min(np.min(y_train), np.min(yhat_train), np.min(y_test), np.min(yhat_test))
    mx = max(np.max(y_train), np.max(yhat_train), np.max(y_test), np.max(yhat_test))

    axes[0].scatter(y_train, yhat_train, alpha=0.7)
    axes[0].plot([mn, mx], [mn, mx], linestyle="--")
    axes[0].set_xlabel("Observed KF")
    axes[0].set_ylabel("Predicted KF")
    axes[0].set_title(f"{model_name} - Train")

    axes[1].scatter(y_test, yhat_test, alpha=0.7)
    axes[1].plot([mn, mx], [mn, mx], linestyle="--")
    axes[1].set_xlabel("Observed KF")
    axes[1].set_ylabel("Predicted KF")
    axes[1].set_title(f"{model_name} - Test")

    plt.tight_layout()
    out_path = os.path.join(out_dir, f"{model_name}_observed_vs_predicted.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def detect_target_col(df):
    candidates = [c for c in df.columns if c.strip().lower() == "kf"]
    if not candidates:
        raise ValueError("Could not find target column KF in the input file.")
    return candidates[0]

def get_feature_groups(df, target_col):
    cat_cols = [c for c in ["PFAS", "Adsorbents"] if c in df.columns]
    feature_cols = [c for c in df.columns if c != target_col]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    return feature_cols, cat_cols, num_cols

def apply_log_iqr_screening(df, target_col):
    temp = df.copy()
    temp["_log_kf"] = np.log10(temp[target_col] + 1.0)

    q1 = temp["_log_kf"].quantile(0.25)
    q3 = temp["_log_kf"].quantile(0.75)
    iqr = q3 - q1
    lb = q1 - 1.5 * iqr
    ub = q3 + 1.5 * iqr

    kept = temp[(temp["_log_kf"] >= lb) & (temp["_log_kf"] <= ub)].drop(columns=["_log_kf"])
    removed = len(temp) - len(kept)

    print("\nIQR screening on log10(KF + 1)")
    print(f"Q1={q1:.3f}, Q3={q3:.3f}, IQR={iqr:.3f}, lower={lb:.3f}, upper={ub:.3f}")
    print(f"Rows removed: {removed}")
    return kept

def build_preprocessor(cat_cols, num_cols):
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )
    return preprocessor

def summarize_cv(df_metrics):
    rows = []
    for model in df_metrics["Model"].unique():
        sub = df_metrics[df_metrics["Model"] == model]
        row = {"Model": model}
        for col in ["Train_R2", "Train_RMSE", "Train_MSE", "Train_MAE",
                    "Test_R2", "Test_RMSE", "Test_MSE", "Test_MAE"]:
            row[col] = f"{sub[col].mean():.3f} ± {sub[col].std(ddof=1):.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# RNN / LSTM TABULAR COMPARATOR
# ---------------------------------------------------------------------
class TabularLSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size=32, dense_size=16):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, dense_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(dense_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.relu(self.fc1(out))
        out = self.fc2(out)
        return out

class TorchRNNWrapper:
    def __init__(self, hidden_size=32, dense_size=16, learning_rate=0.001,
                 batch_size=16, epochs=1000, patience=30, random_state=42):
        self.hidden_size = hidden_size
        self.dense_size = dense_size
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.random_state = random_state
        self.model = None

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1, 1)

        idx = np.arange(len(X))
        rng = np.random.default_rng(self.random_state)
        rng.shuffle(idx)
        split = int(len(X) * 0.85)
        tr_idx, va_idx = idx[:split], idx[split:]

        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]

        X_tr = X_tr.reshape(len(X_tr), 1, X_tr.shape[1])
        X_va = X_va.reshape(len(X_va), 1, X_va.shape[1])

        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
            batch_size=self.batch_size,
            shuffle=True,
        )

        self.model = TabularLSTMRegressor(
            input_size=X.shape[1],
            hidden_size=self.hidden_size,
            dense_size=self.dense_size
        )
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()

        best_state = None
        best_val = float("inf")
        patience_counter = 0

        for epoch in range(self.epochs):
            self.model.train()
            for xb, yb in train_loader:
                optimizer.zero_grad()
                pred = self.model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()

            self.model.eval()
            with torch.no_grad():
                val_pred = self.model(torch.tensor(X_va))
                val_loss = criterion(val_pred, torch.tensor(y_va)).item()

            if val_loss < best_val - 1e-8:
                best_val = val_loss
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= self.patience:
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        X = X.reshape(len(X), 1, X.shape[1])
        self.model.eval()
        with torch.no_grad():
            pred = self.model(torch.tensor(X)).numpy().ravel()
        return pred


# ---------------------------------------------------------------------
# MODEL FIT / PREDICT HELPERS
# ---------------------------------------------------------------------
def fit_predict_model(cfg, cat_cols, num_cols, X_train, y_train, X_test):
    preprocessor = build_preprocessor(cat_cols, num_cols)

    if cfg["type"] == "sklearn":
        model = Pipeline([
            ("preprocessor", preprocessor),
            ("model", cfg["estimator"])
        ])
        model.fit(X_train, y_train)
        yhat_train = model.predict(X_train)
        yhat_test = model.predict(X_test)
        return model, yhat_train, yhat_test

    # torch RNN
    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)
    if hasattr(X_train_trans, "toarray"):
        X_train_trans = X_train_trans.toarray()
        X_test_trans = X_test_trans.toarray()

    model = TorchRNNWrapper(**cfg["params"], random_state=RANDOM_STATE)
    model.fit(X_train_trans, y_train)
    yhat_train = model.predict(X_train_trans)
    yhat_test = model.predict(X_test_trans)
    return (preprocessor, model), yhat_train, yhat_test


# ---------------------------------------------------------------------
# FIGURE GENERATION
# ---------------------------------------------------------------------
def save_continuous_heatmap(df, target_col, out_dir):
    cat_cols = [c for c in ["PFAS", "Adsorbents"] if c in df.columns]
    continuous_cols = [c for c in df.columns if c not in cat_cols + [target_col]]

    preferred_order = [
        "Basicity (B)", "Polarizability (P)", "Molar refractivity (R)",
        "Acidity (A)", "Molecular volume (V)", "Temperature°C",
        "SSA", "Total Pure Volume", "PZC (pH)", "pH", target_col
    ]
    ordered_cols = [c for c in preferred_order if c in df.columns]
    for c in continuous_cols + [target_col]:
        if c not in ordered_cols:
            ordered_cols.append(c)

    corr = df[ordered_cols].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(11, 9), dpi=300)
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(ordered_cols)))
    ax.set_yticks(np.arange(len(ordered_cols)))
    ax.set_xticklabels(ordered_cols, rotation=55, ha="right", fontsize=10)
    ax.set_yticklabels(ordered_cols, fontsize=10)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            val = corr.values[i, j]
            txt_color = "white" if abs(val) > 0.50 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=9)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson r", fontsize=11)
    ax.set_title("Pearson correlation heatmap of continuous predictors used in the modelling framework", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "continuous_only_pearson_heatmap.png"), bbox_inches="tight")
    plt.close(fig)

def save_categorical_effects(df, target_col, out_dir):
    cat_cols = [c for c in ["PFAS", "Adsorbents"] if c in df.columns]

    def eta_squared_oneway(data, group_col, value_col):
        groups = [g[value_col].values for _, g in data.groupby(group_col)]
        grand_mean = data[value_col].mean()
        ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
        ss_total = ((data[value_col] - grand_mean) ** 2).sum()
        eta2 = ss_between / ss_total if ss_total > 0 else np.nan
        f_stat, p_val = stats.f_oneway(*groups)
        return eta2, p_val

    eta_rows = []
    for c in cat_cols:
        eta2, pval = eta_squared_oneway(df[[c, target_col]].copy(), c, target_col)
        eta_rows.append({"Categorical variable": c, "Eta-squared": eta2, "p-value": pval})

    eta_df = pd.DataFrame(eta_rows)
    eta_df.to_csv(os.path.join(out_dir, "categorical_eta_squared_effects.csv"), index=False)

    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    bars = ax.bar(eta_df["Categorical variable"], eta_df["Eta-squared"])
    ax.set_ylabel("Eta-squared (η²)")
    ax.set_title("Grouped categorical effects of PFAS identity and adsorbent type on KF")
    for bar, val, p in zip(bars, eta_df["Eta-squared"], eta_df["p-value"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"η²={val:.2f}\np={p:.2g}",
                ha='center', va='bottom', fontsize=9)
    ax.set_ylim(0, max(eta_df["Eta-squared"]) * 1.35 if len(eta_df) else 1)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "categorical_eta_squared_effects.png"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------
# CROSS-VALIDATION
# ---------------------------------------------------------------------
def run_three_fold_cv(dev_df, target_col, feature_cols, cat_cols, num_cols, out_dir):
    cv_rows = []
    kf = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    dev_X = dev_df[feature_cols].reset_index(drop=True)
    dev_y = dev_df[target_col].reset_index(drop=True)

    for fold_id, (tr_idx, te_idx) in enumerate(kf.split(dev_X), start=1):
        X_tr = dev_X.iloc[tr_idx].copy()
        y_tr = dev_y.iloc[tr_idx].values
        X_te = dev_X.iloc[te_idx].copy()
        y_te = dev_y.iloc[te_idx].values

        for model_name, cfg in MODEL_CONFIGS.items():
            fitted, yhat_tr, yhat_te = fit_predict_model(cfg, cat_cols, num_cols, X_tr, y_tr, X_te)

            tr = metrics_dict(y_tr, yhat_tr)
            te = metrics_dict(y_te, yhat_te)

            cv_rows.append({
                "Fold": f"K{fold_id}",
                "Model": model_name,
                "Train_R2": tr["R2"], "Train_RMSE": tr["RMSE"], "Train_MSE": tr["MSE"], "Train_MAE": tr["MAE"],
                "Test_R2": te["R2"], "Test_RMSE": te["RMSE"], "Test_MSE": te["MSE"], "Test_MAE": te["MAE"],
            })

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(os.path.join(out_dir, "cv_foldwise_metrics.csv"), index=False)
    summarize_cv(cv_df).to_csv(os.path.join(out_dir, "cv_average_metrics.csv"), index=False)
    return cv_df


# ---------------------------------------------------------------------
# HOLDOUT WORKFLOW (70/15/15)
# ---------------------------------------------------------------------
def run_holdout_workflow(df, target_col, feature_cols, cat_cols, num_cols, out_dir):
    plot_dir = os.path.join(out_dir, "observed_vs_predicted_plots")
    ensure_dir(plot_dir)

    dev_df, test_df = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_df, val_df = train_test_split(dev_df, test_size=VAL_SIZE_WITHIN_DEV, random_state=RANDOM_STATE)

    holdout_rows = []
    for model_name, cfg in MODEL_CONFIGS.items():
        X_train = train_df[feature_cols]
        y_train = train_df[target_col].values
        X_test = test_df[feature_cols]
        y_test = test_df[target_col].values

        fitted, yhat_train, yhat_test = fit_predict_model(cfg, cat_cols, num_cols, X_train, y_train, X_test)

        tr = metrics_dict(y_train, yhat_train)
        te = metrics_dict(y_test, yhat_test)

        holdout_rows.append({
            "Model": model_name,
            "Train_R2": tr["R2"], "Train_RMSE": tr["RMSE"], "Train_MSE": tr["MSE"], "Train_MAE": tr["MAE"],
            "Test_R2": te["R2"], "Test_RMSE": te["RMSE"], "Test_MSE": te["MSE"], "Test_MAE": te["MAE"],
        })

        save_observed_predicted_plot(y_train, yhat_train, y_test, yhat_test, model_name, plot_dir)

    holdout_df = pd.DataFrame(holdout_rows).sort_values("Test_R2", ascending=False)
    holdout_df.to_csv(os.path.join(out_dir, "holdout_metrics_70_15_15.csv"), index=False)
    return holdout_df, dev_df, test_df


# ---------------------------------------------------------------------
# GROUPED VALIDATION
# ---------------------------------------------------------------------
def run_grouped_validation(df, group_col, target_col, feature_cols, cat_cols, num_cols, out_dir, out_name):
    """
    Generic grouped validation:
    - Leave one group out at a time
    - Aggregate pooled predictions across all test groups
    """
    group_rows = []
    pooled_predictions = {}

    unique_groups = sorted(df[group_col].dropna().astype(str).unique())

    for model_name in MODEL_CONFIGS.keys():
        pooled_predictions[model_name] = {"y_true": [], "y_pred": []}

    for grp in unique_groups:
        train_df = df[df[group_col].astype(str) != grp].copy()
        test_df = df[df[group_col].astype(str) == grp].copy()

        if len(train_df) == 0 or len(test_df) == 0:
            continue

        X_train = train_df[feature_cols]
        y_train = train_df[target_col].values
        X_test = test_df[feature_cols]
        y_test = test_df[target_col].values

        for model_name, cfg in MODEL_CONFIGS.items():
            fitted, yhat_train, yhat_test = fit_predict_model(cfg, cat_cols, num_cols, X_train, y_train, X_test)
            pooled_predictions[model_name]["y_true"].extend(y_test.tolist())
            pooled_predictions[model_name]["y_pred"].extend(yhat_test.tolist())

    # pooled summary
    for model_name, res in pooled_predictions.items():
        y_true = np.array(res["y_true"])
        y_pred = np.array(res["y_pred"])
        if len(y_true) == 0:
            continue
        m = metrics_dict(y_true, y_pred)
        group_rows.append({
            "Model": model_name,
            "Pooled R2": m["R2"],
            "Pooled RMSE": m["RMSE"],
            "Pooled MSE": m["MSE"],
            "Pooled MAE": m["MAE"],
        })

    group_df = pd.DataFrame(group_rows).sort_values("Pooled R2", ascending=False)
    group_df.to_csv(os.path.join(out_dir, out_name), index=False)
    return group_df


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------
def main():
    ensure_dir(OUT_DIR)

    df = pd.read_csv(INPUT_CSV)
    df.columns = [c.strip() for c in df.columns]

    target_col = detect_target_col(df)
    feature_cols, cat_cols, num_cols = get_feature_groups(df, target_col)

    # Convert numerics and clean missing
    for c in num_cols + [target_col]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in cat_cols:
        df[c] = df[c].astype(str)

    df = df.dropna(subset=feature_cols + [target_col]).copy()

    if USE_LOG_IQR_SCREENING:
        df = apply_log_iqr_screening(df, target_col)

    print("Dataset shape after cleaning:", df.shape)

    # Figures
    save_continuous_heatmap(df, target_col, OUT_DIR)
    save_categorical_effects(df, target_col, OUT_DIR)

    # Holdout workflow
    holdout_df, dev_df, test_df = run_holdout_workflow(df, target_col, feature_cols, cat_cols, num_cols, OUT_DIR)

    # 3-fold CV
    cv_df = run_three_fold_cv(dev_df, target_col, feature_cols, cat_cols, num_cols, OUT_DIR)

    # Grouped validations
    if RUN_LOPO_PFAS and "PFAS" in df.columns:
        lopo_df = run_grouped_validation(
            df=df,
            group_col="PFAS",
            target_col=target_col,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            num_cols=num_cols,
            out_dir=OUT_DIR,
            out_name="lopo_pfas_metrics.csv"
        )
    else:
        lopo_df = None

    if RUN_LOAO and "Adsorbents" in df.columns:
        loao_df = run_grouped_validation(
            df=df,
            group_col="Adsorbents",
            target_col=target_col,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            num_cols=num_cols,
            out_dir=OUT_DIR,
            out_name="loao_adsorbent_metrics.csv"
        )
    else:
        loao_df = None

    print("\nSaved outputs to:", OUT_DIR)
    print("Main output files:")
    print("- holdout_metrics_70_15_15.csv")
    print("- cv_foldwise_metrics.csv")
    print("- cv_average_metrics.csv")
    if lopo_df is not None:
        print("- lopo_pfas_metrics.csv")
    if loao_df is not None:
        print("- loao_adsorbent_metrics.csv")
    print("- observed_vs_predicted_plots/*.png")
    print("- continuous_only_pearson_heatmap.png")
    print("- categorical_eta_squared_effects.png")
    print("- categorical_eta_squared_effects.csv")

if __name__ == "__main__":
    main()
