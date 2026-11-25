import os
import shutil
import sqlite3
import numpy as np
import pandas as pd


RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")

CITY_MAP = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
}

AUTO_RENEW_MAP = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}


def audit_raw_tables(subs_raw: pd.DataFrame, rech_raw: pd.DataFrame) -> None:
    print("=== PART A: TASK 2 — RAW AUDIT ===")
    for name, df in [("subscribers.csv", subs_raw), ("recharges.csv", rech_raw)]:
        print(f"\n[{name}] Shape: {df.shape}")
        for col in df.columns:
            null_cnt = int(df[col].isna().sum())
            null_pct = (null_cnt / len(df)) * 100.0
            print(f"  {col:25s} dtype={str(df[col].dtype):10s} missing={null_cnt:4d} ({null_pct:5.2f}%)")

    age_num = pd.to_numeric(subs_raw["age"], errors="coerce")
    bad_age = int(((age_num < 10) | (age_num > 100)).sum())
    non_num_amt = int(pd.to_numeric(rech_raw["amount_inr"], errors="coerce").isna().sum())
    orphan_subs = int((~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])).sum())

    print("\n--- Reference Audit Summary ---")
    print(f"subscribers rows: {len(subs_raw)}")
    print(f"subscribers exact duplicates: {int(subs_raw.duplicated().sum())}")
    print(f"subscribers distinct subscriber_id: {subs_raw['subscriber_id'].nunique()}")
    print(f"subscribers blank age: {int(subs_raw['age'].isna().sum())}")
    print(f"subscribers age outside 10-100: {bad_age}")
    print(f"subscribers blank payment_mode: {int(subs_raw['payment_mode'].isna().sum())}")
    print(f"subscribers distinct raw city spellings: {subs_raw['city'].nunique(dropna=True)}")
    print(f"subscribers distinct raw auto_renew spellings: {subs_raw['auto_renew'].nunique(dropna=True)}")
    print(f"subscribers blank next_cycle_recharge_inr: {int(subs_raw['next_cycle_recharge_inr'].isna().sum())}")

    print(f"recharges rows: {len(rech_raw)}")
    print(f"recharges exact duplicates: {int(rech_raw.duplicated().sum())}")
    print(f"recharges distinct recharge_id: {rech_raw['recharge_id'].nunique()}")
    print(f"recharges non-plain-numeric amount_inr: {non_num_amt}")
    print(f"recharges distinct raw status spellings: {rech_raw['status'].nunique(dropna=True)}")
    print(f"recharges orphan subscriber_id rows: {orphan_subs}")


def clean_subscribers(subs_raw: pd.DataFrame) -> pd.DataFrame:
    df = subs_raw.drop_duplicates().copy()
    city_norm = df["city"].astype(str).str.strip().str.lower()
    df["city"] = city_norm.map(CITY_MAP)

    ar_norm = df["auto_renew"].astype(str).str.strip().str.lower()
    df["auto_renew"] = ar_norm.map(AUTO_RENEW_MAP)

    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df.loc[(df["age"] < 10) | (df["age"] > 100), "age"] = np.nan

    print("\n=== PART A: TASK 3 — CLEAN SUBSCRIBERS ===")
    print(f"Rows remaining: {len(df)}")
    print("City counts:", df["city"].value_counts().to_dict())
    print("auto_renew counts:", df["auto_renew"].value_counts().to_dict())
    print(f"Missing age: {int(df['age'].isna().sum())}, Missing payment_mode: {int(df['payment_mode'].isna().sum())}")
    churned_n = int(df["churned"].sum())
    print(f"Churned: {churned_n} ({churned_n / len(df) * 100:.2f}%)")
    return df


def clean_recharges(rech_raw: pd.DataFrame, subs_clean: pd.DataFrame) -> pd.DataFrame:
    df = rech_raw.drop_duplicates().copy()
    before_orphan = len(df)
    df = df[df["subscriber_id"].isin(subs_clean["subscriber_id"])].copy()
    removed_orphans = before_orphan - len(df)

    df["status"] = df["status"].astype(str).str.strip().str.lower()

    parsed_amt = pd.to_numeric(df["amount_inr"], errors="coerce")
    rebuilt_mask = parsed_amt.isna()
    rebuilt_count = int(rebuilt_mask.sum())

    sub_monthly = subs_clean.set_index("subscriber_id")["monthly_recharge_inr"]
    df["amount_inr"] = parsed_amt
    df.loc[rebuilt_mask, "amount_inr"] = df.loc[rebuilt_mask, "subscriber_id"].map(sub_monthly)
    df["amount_inr"] = df["amount_inr"].astype(float)

    df["recharge_date"] = pd.to_datetime(df["recharge_date"]).dt.strftime("%Y-%m-%d")

    print("\n=== PART A: TASK 4 — CLEAN RECHARGES ===")
    print(f"Removed exact duplicates: {len(rech_raw) - before_orphan}")
    print(f"Removed orphan subscriber rows: {removed_orphans}")
    print(f"Rows remaining: {len(df)}")
    print(f"Amounts rebuilt from monthly_recharge_inr: {rebuilt_count}")
    print("Status counts:", df["status"].value_counts().to_dict())
    total_succ = df.loc[df["status"] == "success", "amount_inr"].sum()
    print(f"Total successful recharge amount INR: {total_succ:,.0f}")
    return df


def store_and_query(subs: pd.DataFrame, rech: pd.DataFrame, plans: pd.DataFrame) -> None:
    os.makedirs(CLEAN_DIR, exist_ok=True)
    subs.to_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), index=False)
    rech.to_csv(os.path.join(CLEAN_DIR, "recharges.csv"), index=False)
    shutil.copyfile(os.path.join(RAW_DIR, "plans.csv"), os.path.join(CLEAN_DIR, "plans.csv"))

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    try:
        subs.to_sql("subscribers", conn, index=False, if_exists="replace")
        rech.to_sql("recharges", conn, index=False, if_exists="replace")
        plans.to_sql("plans", conn, index=False, if_exists="replace")

        with open(SQL_PATH, "r", encoding="utf-8") as f:
            raw_sql = f.read()
        statements = [s.strip() for s in raw_sql.split(";") if s.strip()]

        print("\n=== PART A: TASK 5 — SQL QUERIES ===")
        q1_df = pd.read_sql_query(statements[0], conn)
        print("\n[Q1 — Revenue by plan]")
        print(q1_df.to_string(index=False))

        merged = (
            rech[rech["status"] == "success"]
            .merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id")
            .merge(plans[["plan_id", "plan_name"]], on="plan_id")
        )
        pb = merged.groupby("plan_name").agg(
            total_revenue_inr=("amount_inr", "sum"),
            avg_recharge_inr=("amount_inr", "mean"),
            distinct_subscribers=("subscriber_id", "nunique"),
        )
        prem = pb.loc["Premium"]
        print(
            f"Pandas groupby confirmation (Premium): sum={prem['total_revenue_inr']:.0f}, "
            f"avg={prem['avg_recharge_inr']:.2f}, distinct={int(prem['distinct_subscribers'])}"
        )

        q2_df = pd.read_sql_query(statements[1], conn)
        print(f"\n[Q2 — Never successfully recharged]: total={len(q2_df)}, tenure_months==0: {int((q2_df['tenure_months'] == 0).sum())}")

        q3_df = pd.read_sql_query(statements[2], conn)
        rank1_counts = q3_df[q3_df["rnk"] == 1].groupby("city")["subscriber_id"].count().to_dict()
        rownum1_counts = q3_df[q3_df["row_num"] == 1].groupby("city")["subscriber_id"].count().to_dict()
        print("\n[Q3 — Rank 1 counts per city]:", rank1_counts)
        print("[Q3 — Row_number 1 counts per city]:", rownum1_counts)
        print("[Q3 — Kolkata top 4]:")
        print(q3_df[q3_df["city"] == "Kolkata"].head(4).to_string(index=False))

        q4_df = pd.read_sql_query(statements[3], conn)
        print("\n[Q4 — Running total for TP00010]:")
        print(q4_df.to_string(index=False))
    finally:
        conn.close()


def main() -> None:
    subs_raw = pd.read_csv(os.path.join(RAW_DIR, "subscribers.csv"), keep_default_na=True)
    rech_raw = pd.read_csv(os.path.join(RAW_DIR, "recharges.csv"), keep_default_na=True)
    plans_raw = pd.read_csv(os.path.join(RAW_DIR, "plans.csv"))

    audit_raw_tables(subs_raw, rech_raw)
    subs_clean = clean_subscribers(subs_raw)
    rech_clean = clean_recharges(rech_raw, subs_clean)
    store_and_query(subs_clean, rech_clean, plans_raw)


if __name__ == "__main__":
    main()