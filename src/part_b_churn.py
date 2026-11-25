import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_feature_table


CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def eval_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def business_cost(y_true: pd.Series, y_pred: np.ndarray) -> int:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return int(1200 * fn + 300 * fp)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(CLEAN_DIR, "recharges.csv"))

    df = build_feature_table(subs, rech)
    print("=== PART B: TASK 1 & 2 — CLASS BALANCE & FEATURES ===")
    print(f"Class balance: {int(df['churned'].sum())} of {len(df)} ({df['churned'].mean() * 100:.2f}%)")
    print(f"Missing recency_days: {int(df['recency_days'].isna().sum())}")

    X = df[ALL_FEATURES].copy()
    y = df["churned"].astype(int).copy()

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
    )
    print(
        f"Split sizes: train={len(X_train)} (churn={int(y_train.sum())}), "
        f"val={len(X_val)} (churn={int(y_val.sum())}), "
        f"test={len(X_test)} (churn={int(y_test.sum())})"
    )

    print("\n=== PART B: TASK 2(c) — LEAKAGE EXPERIMENT ===")
    leaky_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leaky_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    X_leaky_train = df.loc[X_train.index, leaky_num + leaky_cat]
    X_leaky_val = df.loc[X_val.index, leaky_num + leaky_cat]

    leaky_rf = Pipeline(
        [
            ("prep", make_preprocessor(leaky_num, leaky_cat)),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )
    leaky_rf.fit(X_leaky_train, y_train)
    leaky_pred = leaky_rf.predict(X_leaky_val)
    print(
        f"WITH leakage    -> val accuracy={accuracy_score(y_val, leaky_pred):.4f}, "
        f"val F1={f1_score(y_val, leaky_pred):.4f}"
    )

    clean_rf_default = Pipeline(
        [
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )
    clean_rf_default.fit(X_train, y_train)
    clean_pred = clean_rf_default.predict(X_val)
    print(
        f"WITHOUT leakage -> val accuracy={accuracy_score(y_val, clean_pred):.4f}, "
        f"val F1={f1_score(y_val, clean_pred):.4f}"
    )

    print("\n=== PART B: TASK 3 — PREPROCESSING ===")
    prep = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_train_t = prep.fit_transform(X_train)
    X_val_t = prep.transform(X_val)
    assert not np.isnan(X_train_t).any(), "NaNs remain in transformed X_train"
    assert not np.isnan(X_val_t).any(), "NaNs remain in transformed X_val"

    num_imp = prep.named_transformers_["num"].named_steps["imputer"]
    num_scl = prep.named_transformers_["num"].named_steps["scaler"]
    age_idx = NUMERIC_FEATURES.index("age")
    ten_idx = NUMERIC_FEATURES.index("tenure_months")
    print(f"Output columns: {X_train_t.shape[1]}")
    print(f"Learned median age (train): {num_imp.statistics_[age_idx]:.1f}")
    print(
        f"Scaler mean tenure_months (train): {num_scl.mean_[ten_idx]:.2f} vs "
        f"full-data mean: {df['tenure_months'].mean():.2f}"
    )

    print("\n=== PART B: TASK 4 — BASELINES & OVERFITTING ===")
    maj_pred = np.zeros_like(y_val)
    print(f"Majority baseline -> val accuracy={accuracy_score(y_val, maj_pred):.3f}, val F1={f1_score(y_val, maj_pred):.3f}")

    lr_base = Pipeline(
        [
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    lr_base.fit(X_train, y_train)
    lr_m = eval_metrics(y_val, lr_base.predict(X_val))
    print(
        f"LogisticRegression -> acc={lr_m['accuracy']:.3f}, prec={lr_m['precision']:.3f}, "
        f"rec={lr_m['recall']:.3f}, f1={lr_m['f1']:.3f}"
    )

    dt_unrestricted = Pipeline(
        [
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", DecisionTreeClassifier(random_state=42)),
        ]
    )
    dt_unrestricted.fit(X_train, y_train)
    print(
        f"Unrestricted DecisionTree -> train acc={accuracy_score(y_train, dt_unrestricted.predict(X_train)):.3f}, "
        f"val F1={f1_score(y_val, dt_unrestricted.predict(X_val)):.3f}"
    )
    print(
        f"Default RandomForest      -> train acc={accuracy_score(y_train, clean_rf_default.predict(X_train)):.3f}, "
        f"val F1={f1_score(y_val, clean_pred):.3f}"
    )

    print("\nDecisionTree max_depth sweep (1..10):")
    for d in range(1, 11):
        dt = Pipeline(
            [
                ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                ("clf", DecisionTreeClassifier(max_depth=d, random_state=42)),
            ]
        )
        dt.fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, dt.predict(X_train))
        va_f1 = f1_score(y_val, dt.predict(X_val))
        print(f"  depth={d:2d} -> train_acc={tr_acc:.3f}, val_f1={va_f1:.3f}")

    print("\n=== PART B: TASK 5 — GRIDSEARCHCV ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid = GridSearchCV(
        Pipeline(
            [
                ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                ("clf", LogisticRegression(max_iter=1000)),
            ]
        ),
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    lr_best_idx = lr_grid.best_index_
    print(
        f"LR GridSearch -> combinations={len(lr_grid.cv_results_['params'])}, "
        f"fits={len(lr_grid.cv_results_['params']) * 5}, best_params={lr_grid.best_params_}, "
        f"CV F1={lr_grid.best_score_:.3f} (std={lr_grid.cv_results_['std_test_score'][lr_best_idx]:.3f})"
    )

    rf_grid = GridSearchCV(
        Pipeline(
            [
                ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                ("clf", RandomForestClassifier(random_state=42)),
            ]
        ),
        param_grid={
            "clf__n_estimators": [50, 100, 150],
            "clf__max_depth": [3, 4, 5, 6, 8],
            "clf__max_features": [3, 4, 5],
        },
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    rf_best_idx = rf_grid.best_index_
    print(
        f"RF GridSearch -> combinations={len(rf_grid.cv_results_['params'])}, "
        f"fits={len(rf_grid.cv_results_['params']) * 5}, best_params={rf_grid.best_params_}, "
        f"CV F1={rf_grid.best_score_:.3f} (std={rf_grid.cv_results_['std_test_score'][rf_best_idx]:.3f})"
    )

    print("\n=== PART B: TASK 6 — THRESHOLD SELECTION & TEST EVALUATION ===")
    thresholds = [round(t, 2) for t in np.arange(0.10, 0.91, 0.05)]

    def best_val_threshold(model) -> tuple[float, int]:
        probs = model.predict_proba(X_val)[:, 1]
        best_t, best_c = 0.50, 10**9
        for t in thresholds:
            preds = (probs >= t).astype(int)
            c = business_cost(y_val, preds)
            if c < best_c:
                best_c = c
                best_t = t
        return best_t, best_c

    rf_thresh, rf_val_cost = best_val_threshold(rf_grid.best_estimator_)
    lr_thresh, lr_val_cost = best_val_threshold(lr_grid.best_estimator_)
    print(f"Validation optimal -> RF: threshold={rf_thresh:.2f}, cost=INR {rf_val_cost:,}")
    print(f"Validation optimal -> LR: threshold={lr_thresh:.2f}, cost=INR {lr_val_cost:,}")

    for name, est, thr in [
        ("Tuned RandomForest", rf_grid.best_estimator_, rf_thresh),
        ("Tuned LogisticRegression", lr_grid.best_estimator_, lr_thresh),
    ]:
        test_probs = est.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()
        m = eval_metrics(y_test, test_preds)
        c = business_cost(y_test, test_preds)
        print(
            f"[TEST] {name} (thr={thr:.2f}): TN={tn}, FP={fp}, FN={fn}, TP={tp} | "
            f"prec={m['precision']:.3f}, rec={m['recall']:.3f}, f1={m['f1']:.3f}, cost=INR {c:,}"
        )

    no_action_cost = business_cost(y_test, np.zeros_like(y_test))
    offer_all_cost = business_cost(y_test, np.ones_like(y_test))
    print(f"[TEST] Reference policies: No action = INR {no_action_cost:,} | Offer everybody = INR {offer_all_cost:,}")

    if rf_val_cost <= lr_val_cost:
        selected_name = "RandomForest"
        selected_model = rf_grid.best_estimator_
    else:
        selected_name = "LogisticRegression"
        selected_model = lr_grid.best_estimator_
    print(f"Selected model based on validation cost: {selected_name}")

    print("\n=== PART B: TASK 7 — FEATURE IMPORTANCE, COEFFICIENTS & PERSISTENCE ===")
    rf_best = rf_grid.best_estimator_
    feat_names = rf_best.named_steps["prep"].get_feature_names_out()
    importances = pd.Series(rf_best.named_steps["clf"].feature_importances_, index=feat_names).sort_values(ascending=False)
    print("Top 5 Random Forest features:")
    for k, v in importances.head(5).items():
        print(f"  {k}: {v:.4f}")

    lr_best = lr_grid.best_estimator_
    lr_coefs = pd.Series(lr_best.named_steps["clf"].coef_[0], index=feat_names)
    for col in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]:
        print(f"LR coef {col}: {lr_coefs[col]:+.4f}")

    model_path = os.path.join(OUT_DIR, "churn_model.joblib")
    joblib.dump(selected_model, model_path)
    reloaded = joblib.load(model_path)

    orig_probs = selected_model.predict_proba(X_test)[:, 1]
    reload_probs = reloaded.predict_proba(X_test)[:, 1]
    assert np.allclose(orig_probs, reload_probs, atol=1e-12), "Reloaded model predictions differ!"
    print("Verified: joblib.load reproduces test probabilities identically.")

    scores_df = pd.DataFrame(
        {
            "subscriber_id": df.loc[X_test.index, "subscriber_id"].values,
            "churn_probability": orig_probs,
            "churned": y_test.values,
        }
    )
    scores_df.to_csv(os.path.join(OUT_DIR, "test_scores.csv"), index=False)
    print(f"Saved {os.path.join(OUT_DIR, 'test_scores.csv')} ({len(scores_df)} rows)")


if __name__ == "__main__":
    main()