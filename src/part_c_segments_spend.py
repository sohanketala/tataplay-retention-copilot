import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"

CLUSTER_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
CORR_COLS = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    test_scores = pd.read_csv(os.path.join(OUT_DIR, "test_scores.csv"))

    print("=== PART C: TASK 1 — K-MEANS SWEEP ===")
    scaler = StandardScaler()
    X_clust = scaler.fit_transform(subs[CLUSTER_COLS])

    models = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_clust)
        sil = silhouette_score(X_clust, labels)
        models[k] = km
        print(f"K={k}: inertia={km.inertia_:.1f}, silhouette={sil:.3f}")

    CHOSEN_K = 4
    km4 = models[CHOSEN_K]
    subs["segment_id"] = km4.predict(X_clust)

    prof = (
        subs.groupby("segment_id")
        .agg(
            size=("subscriber_id", "count"),
            mean_tenure=("tenure_months", "mean"),
            mean_hours=("hours_watched_per_week", "mean"),
            mean_recharge=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
        .reset_index()
    )

    premium_id = int(prof.loc[prof["mean_recharge"].idxmax(), "segment_id"])
    at_risk_id = int(prof.loc[prof["churn_rate"].idxmax(), "segment_id"])

    remaining = [sid for sid in prof["segment_id"] if sid not in (premium_id, at_risk_id)]
    rem_df = prof[prof["segment_id"].isin(remaining)].sort_values("mean_tenure", ascending=False)
    loyal_id = int(rem_df.iloc[0]["segment_id"])
    casual_id = int(rem_df.iloc[1]["segment_id"])

    name_map = {
        premium_id: "Premium",
        at_risk_id: "At-Risk",
        loyal_id: "Loyal Family",
        casual_id: "Budget Casual",
    }
    subs["segment_name"] = subs["segment_id"].map(name_map)
    prof["segment_name"] = prof["segment_id"].map(name_map)

    print(f"\n=== PART C: TASK 2 — PROFILES FOR K={CHOSEN_K} ===")
    print(prof.to_string(index=False))

    new_raw = np.array([[4.0, 15.0, 520.0]])
    new_scaled = (new_raw - scaler.mean_) / scaler.scale_
    dists = np.linalg.norm(km4.cluster_centers_ - new_scaled, axis=1)
    hand_cluster = int(np.argmin(dists))
    pred_cluster = int(km4.predict(new_scaled)[0])
    assert hand_cluster == pred_cluster, "Hand calculation disagrees with kmeans.predict!"

    print("\nHand assignment for (tenure=4, hours=15, monthly_recharge=520):")
    for cid, d in enumerate(dists):
        print(f"  Cluster {cid} ({name_map[cid]}): distance={d:.4f}")
    print(f"Nearest cluster by hand: {hand_cluster} ({name_map[hand_cluster]}) == kmeans.predict: {pred_cluster}")

    seg_out = subs[["subscriber_id", "segment_id", "segment_name"]]
    seg_out.to_csv(os.path.join(OUT_DIR, "segments.csv"), index=False)
    print(f"Saved {os.path.join(OUT_DIR, 'segments.csv')} ({len(seg_out)} rows)")

    print("\n=== PART C: TASK 3 — COLLINEARITY & SPEND MODELS ===")
    corr = subs[CORR_COLS].corr()
    print("Correlation matrix:\n", corr.round(3))
    print("\nPairs with |r| > 0.90:")
    for i in range(len(CORR_COLS)):
        for j in range(i + 1, len(CORR_COLS)):
            r_val = corr.iloc[i, j]
            if abs(r_val) > 0.90:
                print(f"  {CORR_COLS[i]} — {CORR_COLS[j]}: {r_val:.3f}")

    active = subs[subs["churned"] == 0].copy()
    X_sp = active[SPEND_FEATURES]
    y_sp = active["next_cycle_recharge_inr"].astype(float)
    X_tr, X_te, y_tr, y_te = train_test_split(X_sp, y_sp, test_size=0.2, random_state=42)
    print(f"\nSpend split (churned==0): train={len(X_tr)}, test={len(X_te)}")

    alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

    ols_pipe = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
    ols_pipe.fit(X_tr, y_tr)

    ridge_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]),
        param_grid={"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    ridge_grid.fit(X_tr, y_tr)

    lasso_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Lasso(max_iter=10000))]),
        param_grid={"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    lasso_grid.fit(X_tr, y_tr)

    for label, est, cv_r2, alpha in [
        ("LinearRegression", ols_pipe, np.nan, None),
        ("Ridge", ridge_grid.best_estimator_, ridge_grid.best_score_, ridge_grid.best_params_["reg__alpha"]),
        ("Lasso", lasso_grid.best_estimator_, lasso_grid.best_score_, lasso_grid.best_params_["reg__alpha"]),
    ]:
        preds = est.predict(X_te)
        r2 = r2_score(y_te, preds)
        mae = mean_absolute_error(y_te, preds)
        rmse = float(np.sqrt(mean_squared_error(y_te, preds)))
        print(f"{label:17s} | alpha={str(alpha):6s} | CV R2={cv_r2:.4f} | Test R2={r2:.4f} | MAE={mae:.2f} | RMSE={rmse:.2f}")

    lasso_coefs = pd.Series(lasso_grid.best_estimator_.named_steps["reg"].coef_, index=SPEND_FEATURES)
    zero_feats = lasso_coefs[lasso_coefs == 0].index.tolist()
    print("Lasso exact zero coefficients:", zero_feats)

    h_idx = SPEND_FEATURES.index("hours_watched_per_week")
    ols_coefs, ridge30_coefs = [], []
    for k in range(5):
        sub_X = X_tr.sample(frac=0.8, random_state=k)
        sub_y = y_tr.loc[sub_X.index]

        p_ols = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]).fit(sub_X, sub_y)
        p_rdg = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=30))]).fit(sub_X, sub_y)
        ols_coefs.append(p_ols.named_steps["reg"].coef_[h_idx])
        ridge30_coefs.append(p_rdg.named_steps["reg"].coef_[h_idx])

    print(
        f"Stability std (ddof=0) of hours_watched_per_week coef: "
        f"LinearRegression={np.std(ols_coefs, ddof=0):.3f} vs Ridge(alpha=30)={np.std(ridge30_coefs, ddof=0):.3f}"
    )

    print("\n=== PART C: TASK 4 — REVENUE AT RISK ===")
    test_merged = test_scores.merge(subs, on=["subscriber_id", "churned"], how="left")
    best_ridge = ridge_grid.best_estimator_
    test_merged["predicted_next_recharge_inr"] = best_ridge.predict(test_merged[SPEND_FEATURES])
    test_merged["revenue_at_risk_inr"] = (
        test_merged["churn_probability"] * test_merged["predicted_next_recharge_inr"]
    )

    priority_15 = (
        test_merged.sort_values("revenue_at_risk_inr", ascending=False)
        .head(15)[
            [
                "subscriber_id",
                "churn_probability",
                "predicted_next_recharge_inr",
                "revenue_at_risk_inr",
                "segment_name",
                "churned",
            ]
        ]
        .copy()
    )
    priority_15.to_csv(os.path.join(OUT_DIR, "retention_priority.csv"), index=False)
    print(priority_15.to_string(index=False))
    print(f"Top-15 sum of revenue_at_risk_inr: INR {priority_15['revenue_at_risk_inr'].sum():,.2f}")
    print(f"Top-15 actual churned count: {int(priority_15['churned'].sum())} of 15")


if __name__ == "__main__":
    main()