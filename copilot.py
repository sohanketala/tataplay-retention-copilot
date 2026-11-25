import json
import os
import sqlite3
from typing import Literal

import joblib
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError

import mock_llm
from llm_client import call_llm
from src.features import ALL_FEATURES, build_feature_table
from src.part_d_support import (
    POL_DIR,
    build_policy_collection,
    lc_messages_to_dicts,
    retrieve_from_collection,
)


DB_PATH = os.path.join("data", "tataplay.db")
OUT_DIR = "outputs"
MODEL_PATH = os.path.join(OUT_DIR, "churn_model.joblib")
PRIORITY_PATH = os.path.join(OUT_DIR, "retention_priority.csv")
SCORES_PATH = os.path.join(OUT_DIR, "test_scores.csv")
SEGMENTS_PATH = os.path.join(OUT_DIR, "segments.csv")
BRIEFS_PATH = os.path.join(OUT_DIR, "retention_briefs.jsonl")


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def risk_band_from_prob(prob: float) -> Literal["High", "Medium", "Low"]:
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def build_brief(
    subscriber_id: str,
    conn: sqlite3.Connection,
    model,
    scores_df: pd.DataFrame,
    segments_df: pd.DataFrame,
    policy_col,
    valid_policy_files: set[str],
) -> dict:
    sql_check = pd.read_sql_query(
        """
        SELECT
            s.subscriber_id,
            s.tenure_months,
            COALESCE(SUM(CASE WHEN r.status = 'failed' AND r.recharge_date <= '2026-03-31' THEN 1 ELSE 0 END), 0) AS n_failed_6m
        FROM subscribers s
        LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id
        WHERE s.subscriber_id = ?
        GROUP BY s.subscriber_id, s.tenure_months
        """,
        conn,
        params=(subscriber_id,),
    )
    tenure_months = int(sql_check.loc[0, "tenure_months"])
    n_failed = int(sql_check.loc[0, "n_failed_6m"])

    sub_row = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", conn, params=(subscriber_id,))
    rech_rows = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", conn, params=(subscriber_id,))
    feat_row = build_feature_table(sub_row, rech_rows).replace({None: np.nan})

    file_prob = float(scores_df.loc[scores_df["subscriber_id"] == subscriber_id, "churn_probability"].iloc[0])
    recomputed_prob = float(model.predict_proba(feat_row[ALL_FEATURES])[:, 1][0])
    assert round(file_prob, 4) == round(recomputed_prob, 4), (
        f"Probability mismatch for {subscriber_id}: file={file_prob:.6f}, model={recomputed_prob:.6f}"
    )
    band = risk_band_from_prob(file_prob)

    seg_name = str(segments_df.loc[segments_df["subscriber_id"] == subscriber_id, "segment_name"].iloc[0])

    query = (
        f"retention offer for a {band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed} failed recharges"
    )
    hits = retrieve_from_collection(policy_col, query, k=3)
    ctx_blocks = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "RETENTION BRIEF. Reply with one JSON object only and use only the policy context below.\n"
                "{format_instructions}",
            ),
            (
                "human",
                "FACTS:\n"
                "subscriber_id: {subscriber_id}\n"
                "risk_band: {risk_band}\n"
                "tenure_months: {tenure_months}\n"
                "failed_recharges_6m: {failed_recharges_6m}\n"
                "segment: {segment}\n\n"
                "POLICY CONTEXT:\n"
                "{policy_context}",
            ),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    msgs = lc_messages_to_dicts(
        prompt.invoke(
            {
                "subscriber_id": subscriber_id,
                "risk_band": band,
                "tenure_months": int(tenure_months),
                "failed_recharges_6m": int(n_failed),
                "segment": seg_name,
                "policy_context": ctx_blocks,
            }
        )
    )

    brief_obj: RetentionBrief | None = None
    for _ in range(3):
        raw_reply = call_llm(msgs)
        try:
            candidate = parser.parse(raw_reply)
            if candidate.subscriber_id != subscriber_id:
                raise ValueError(f"subscriber_id mismatch: expected {subscriber_id}, got {candidate.subscriber_id}")
            if candidate.risk_band != band:
                raise ValueError(f"risk_band mismatch: expected {band}, got {candidate.risk_band}")
            if candidate.policy_source not in valid_policy_files:
                raise ValueError(f"Invalid policy_source: {candidate.policy_source}")
            brief_obj = candidate
            break
        except (OutputParserException, ValidationError, ValueError) as exc:
            msgs.append({"role": "assistant", "content": raw_reply})
            msgs.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    if brief_obj is None:
        raise RuntimeError(f"Failed to produce valid RetentionBrief for {subscriber_id}")

    return {
        "facts": {
            "subscriber_id": subscriber_id,
            "churn_probability": round(file_prob, 6),
            "risk_band": band,
            "tenure_months": int(tenure_months),
            "failed_recharges_6m": int(n_failed),
            "segment": seg_name,
        },
        "brief": json.loads(brief_obj.model_dump_json()),
    }


def main() -> None:
    print("=== PART D: TASK 5 — RETENTION COPILOT ===")
    mock_llm.reset()
    model = joblib.load(MODEL_PATH)
    priority_df = pd.read_csv(PRIORITY_PATH)
    scores_df = pd.read_csv(SCORES_PATH)
    segments_df = pd.read_csv(SEGMENTS_PATH)
    policy_col = build_policy_collection(size=400, overlap=60, collection_name="copilot_policies")
    valid_files = set(os.listdir(POL_DIR))

    conn = sqlite3.connect(DB_PATH)
    records = []
    try:
        for sid in priority_df["subscriber_id"]:
            rec = build_brief(sid, conn, model, scores_df, segments_df, policy_col, valid_files)
            records.append(rec)
    finally:
        conn.close()

    with open(BRIEFS_PATH, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    band_counts = pd.Series([r["brief"]["risk_band"] for r in records]).value_counts().to_dict()
    action_counts = pd.Series([r["brief"]["recommended_action"] for r in records]).value_counts().to_dict()
    sources = set(r["brief"]["policy_source"] for r in records)

    print(f"Valid & consistent briefs: {len(records)}/15")
    print("Counts by risk_band:", band_counts)
    print("Counts by recommended_action:", action_counts)
    print("Policy sources used:", sources)


if __name__ == "__main__":
    main()