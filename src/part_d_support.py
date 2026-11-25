import glob
import json
import os
import re
from typing import Literal, Optional

import chromadb
from chromadb.utils import embedding_functions
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import call_llm, run_client_demos


RAW_DIR = os.path.join("data", "raw")
POL_DIR = os.path.join("data", "policies")
OUT_DIR = "outputs"

VALID_LABELS = {"billing", "signal", "plan_change", "cancellation"}


def lc_messages_to_dicts(prompt_value) -> list[dict]:
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": role_map[m.type], "content": m.content} for m in prompt_value.to_messages()]


def invoke_llm_from_prompt(prompt_value) -> str:
    return call_llm(lc_messages_to_dicts(prompt_value))


def task2_classification() -> None:
    print("\n=== PART D: TASK 2 — TICKET CLASSIFICATION ===")
    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    readable = tickets[tickets["text"].str.strip() != "..."].copy()
    examples_df = pd.read_csv(os.path.join(RAW_DIR, "few_shot_examples.csv"))

    few_shot_block = "\n".join(
        f"Ticket: {row['text']}\nLabel: {row['label']}" for _, row in examples_df.iterrows()
    )

    weak_sys = "TICKET CLASSIFIER. Classify the ticket."
    zero_sys = (
        "TICKET CLASSIFIER. You are a Tata Play customer support triage assistant. "
        "Classify the customer support ticket into one of these exact four categories: "
        "billing, signal, plan_change, cancellation. "
        "Respond with only the label and do not create new labels."
    )
    few_sys = (
        zero_sys
        + "\n\nUse these examples as a guide:\n"
        + few_shot_block
    )

    results = {}
    for name, sys_prompt in [("weak", weak_sys), ("zero_shot", zero_sys), ("few_shot", few_sys)]:
        mock_llm.reset()
        prompt = ChatPromptTemplate.from_messages([("system", "{sys}"), ("human", "{ticket}")])
        chain = prompt | invoke_llm_from_prompt | StrOutputParser()

        preds = [chain.invoke({"sys": sys_prompt, "ticket": txt}).strip() for txt in readable["text"]]
        results[name] = preds

        valid_cnt = sum(p in VALID_LABELS for p in preds)
        correct_cnt = sum(p == t for p, t in zip(preds, readable["true_category"]))
        recovered_429 = mock_llm._state["calls"] - len(readable)
        print(
            f"[{name:9s}] valid_labels={valid_cnt}/{len(readable)}, "
            f"correct={correct_cnt}/{len(readable)} ({correct_cnt / len(readable) * 100:.2f}%), "
            f"recovered_429={recovered_429}"
        )

    out_df = pd.DataFrame(
        {
            "ticket_id": readable["ticket_id"].values,
            "true_category": readable["true_category"].values,
            "zero_shot": results["zero_shot"],
            "few_shot": results["few_shot"],
        }
    )
    out_df.to_csv(os.path.join(OUT_DIR, "ticket_classification.csv"), index=False)

    errors = readable.copy()
    errors["few_shot"] = results["few_shot"]
    wrong = errors[errors["few_shot"] != errors["true_category"]]
    print("\nFew-shot misclassified tickets:")
    print(wrong[["ticket_id", "true_category", "few_shot", "text"]].to_string(index=False))


class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def task3_extraction() -> None:
    print("\n=== PART D: TASK 3 — STRUCTURED EXTRACTION ===")
    coerced = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=True)
    print(f"Coerced urgency='3' -> value={coerced.urgency}, type={type(coerced.urgency).__name__}")

    for bad_payload in [
        {"subscriber_id": "TP00001", "category": "billing", "urgency": 9, "wants_refund": False},
        {"subscriber_id": "TP00001", "category": "refund", "urgency": 2, "wants_refund": True},
    ]:
        try:
            TicketRecord(**bad_payload)
        except ValidationError as err:
            first_err = err.errors()[0]
            print(f"ValidationError -> field={first_err['loc'][0]}, type={first_err['type']}")

    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "TICKET EXTRACTOR. Extract structured fields.\n{format_instructions}"),
            ("human", "{ticket}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    mock_llm.reset()
    first_pass = 0
    retry_pass = 0
    manual_review = 0
    first_fail_non_json = 0
    first_fail_schema = 0
    valid_records: list[TicketRecord] = []

    out_path = os.path.join(OUT_DIR, "ticket_extractions.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for _, row in tickets.iterrows():
            tid = row["ticket_id"]
            txt = row["text"]
            msgs = lc_messages_to_dicts(prompt.invoke({"ticket": txt}))

            status = "manual_review"
            parsed_obj: TicketRecord | None = None
            attempts = 0

            for attempt in range(3):
                attempts = attempt + 1
                raw_reply = call_llm(msgs)
                try:
                    parsed_obj = parser.parse(raw_reply)
                    status = "valid"
                    if attempt == 0:
                        first_pass += 1
                    else:
                        retry_pass += 1
                    valid_records.append(parsed_obj)
                    break
                except (OutputParserException, ValidationError) as exc:
                    if attempt == 0:
                        if raw_reply.lstrip().startswith("{"):
                            first_fail_schema += 1
                        else:
                            first_fail_non_json += 1
                    msgs.append({"role": "assistant", "content": raw_reply})
                    msgs.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

            if status == "manual_review":
                manual_review += 1

            line = {
                "ticket_id": tid,
                "status": status,
                "attempts": attempts,
                "record": json.loads(parsed_obj.model_dump_json()) if parsed_obj else None,
            }
            f.write(json.dumps(line) + "\n")

    total_attempts = first_pass + 2 * retry_pass + 3 * manual_review
    recovered_429 = mock_llm._state["calls"] - total_attempts
    refund_true = sum(r.wants_refund for r in valid_records)
    null_sub = sum(r.subscriber_id is None for r in valid_records)

    print(f"Valid on 1st attempt: {first_pass}")
    print(f"Valid after retry:    {retry_pass}")
    print(f"Manual review:        {manual_review}")
    print(f"1st-attempt failures: {first_fail_non_json + first_fail_schema} (non-JSON={first_fail_non_json}, schema={first_fail_schema})")
    print(f"Recovered 429s:       {recovered_429}")
    print(f"Valid records stats:  wants_refund=True -> {refund_true}, subscriber_id=None -> {null_sub}")


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    step = size - overlap
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def get_embedding_function():
    try:
        return embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    except Exception:
        return embedding_functions.ONNXMiniLM_L6_V2()


def build_policy_collection(size: int = 400, overlap: int = 60, collection_name: str = "policies"):
    client = chromadb.Client()
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    ef = get_embedding_function()
    col = client.create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    ids, docs, metas = [], [], []
    for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()
        for idx, ch in enumerate(chunk_text(content, size=size, overlap=overlap)):
            ids.append(f"{fname}::chunk_{idx}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": idx})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def retrieve_from_collection(col, query: str, k: int = 3) -> list[dict]:
    res = col.query(query_texts=[query], n_results=k)
    out = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        out.append(
            {
                "source": meta["source"],
                "similarity": float(1.0 - dist),
                "text": doc,
            }
        )
    return out


def task4_rag() -> None:
    print("\n=== PART D: TASK 4 — POLICY RAG ASSISTANT ===")
    chunk_counts = {}
    policy_texts = {}
    for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        policy_texts[fname] = txt
        chunk_counts[fname] = len(chunk_text(txt, size=400, overlap=60))
    print(f"400/60 total chunks: {sum(chunk_counts.values())} -> {chunk_counts}")

    col = build_policy_collection(size=400, overlap=60, collection_name="policies_400_60")
    eval_df = pd.read_csv(os.path.join(RAW_DIR, "policy_eval.csv")).fillna("")

    def retrieve(query: str, k: int = 3) -> list[dict]:
        return retrieve_from_collection(col, query, k=k)

    def kw_words(s: str) -> set[str]:
        return set(re.findall(r"[a-z]+", s.lower())) - mock_llm.STOP

    policy_word_sets = {fn: kw_words(txt) for fn, txt in policy_texts.items()}
    kw_hits = 0

    ans_top1_sims = []
    unans_top1_sims = []
    top3_hits = 0
    top1_hits = 0

    eval_rows = []
    for _, row in eval_df.iterrows():
        q = row["question"]
        exp_file = row["expected_file"]
        hits = retrieve(q, k=3)
        top1_src = hits[0]["source"]
        top1_sim = hits[0]["similarity"]
        h3 = int(exp_file in [h["source"] for h in hits]) if exp_file else 0

        if exp_file:
            ans_top1_sims.append(top1_sim)
            top3_hits += h3
            top1_hits += int(top1_src == exp_file)

            qw = kw_words(q)
            best_kw_file = sorted(
                policy_word_sets.keys(),
                key=lambda fn: (-len(qw & policy_word_sets[fn]), fn),
            )[0]
            if best_kw_file == exp_file:
                kw_hits += 1
        else:
            unans_top1_sims.append(top1_sim)

        eval_rows.append((q, exp_file, row["expected_fact"], hits, top1_src, top1_sim, h3))

    print(f"Answerable top-3 hits: {top3_hits}/12, top-1 hits: {top1_hits}/12")
    print(f"Answerable top-1 sim range: {min(ans_top1_sims):.3f} to {max(ans_top1_sims):.3f} (mean {sum(ans_top1_sims)/len(ans_top1_sims):.3f})")
    print("Unanswerable top-1 sims:", [round(x, 3) for x in unans_top1_sims])
    print(f"Keyword baseline top-1 accuracy: {kw_hits}/12")

    threshold = round((min(ans_top1_sims) + max(unans_top1_sims)) / 2.0, 2)
    print(f"Chosen rejection threshold: {threshold:.2f} (margin={min(ans_top1_sims) - max(unans_top1_sims):.3f})")

    def answer(question: str) -> tuple[str, list[str]]:
        hits = retrieve(question, k=3)
        if hits[0]["similarity"] < threshold:
            return "I don't have enough information to answer that.", []
        ctx_blocks = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        user_msg = f"CONTEXT:\n{ctx_blocks}\nQUESTION:\n{question}"
        sys_msg = (
            "POLICY ASSISTANT. Answer the question using only the context below. "
            "If the context does not contain the answer, say I don't have enough information to answer that."
        )
        ans = call_llm([{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}])
        return ans, [h["source"] for h in hits]

    mock_llm.reset()
    grounded_fact_hits = 0
    unans_fallbacks = 0
    rag_records = []

    for q, exp_file, exp_fact, hits, top1_src, top1_sim, h3 in eval_rows:
        g_ans, _ = answer(q)
        ctx_blocks = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        u_ans = call_llm(
            [
                {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
                {"role": "user", "content": f"CONTEXT:\n{ctx_blocks}\nQUESTION:\n{q}"},
            ]
        )

        if exp_file:
            if exp_fact.lower() in g_ans.lower():
                grounded_fact_hits += 1
        else:
            if g_ans.strip() == "I don't have enough information to answer that.":
                unans_fallbacks += 1

        rag_records.append(
            {
                "question": q,
                "expected_file": exp_file,
                "top1_source": top1_src,
                "top1_similarity": round(top1_sim, 4),
                "hit_at_3": h3,
                "grounded_answer": g_ans,
                "ungrounded_answer": u_ans,
            }
        )

    pd.DataFrame(rag_records).to_csv(os.path.join(OUT_DIR, "rag_eval.csv"), index=False)
    print(f"Grounded answerable fact hits: {grounded_fact_hits}/12 | Unanswerable exact fallbacks: {unans_fallbacks}/4")

    col_small = build_policy_collection(size=200, overlap=30, collection_name="policies_200_30")
    small_chunks = sum(len(chunk_text(txt, size=200, overlap=30)) for txt in policy_texts.values())
    mock_llm.reset()
    in_top3_fact = 0
    small_ans_fact = 0

    for _, row in eval_df[eval_df["expected_file"] != ""].iterrows():
        q = row["question"]
        exp_fact = row["expected_fact"]
        hits = retrieve_from_collection(col_small, q, k=3)
        joined_chunks = " ".join(h["text"] for h in hits)
        if exp_fact.lower() in joined_chunks.lower():
            in_top3_fact += 1
        ctx_blocks = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        g_ans = call_llm(
            [
                {
                    "role": "system",
                    "content": "POLICY ASSISTANT. Answer using only the context below.",
                },
                {"role": "user", "content": f"CONTEXT:\n{ctx_blocks}\nQUESTION:\n{q}"},
            ]
        )
        if exp_fact.lower() in g_ans.lower():
            small_ans_fact += 1

    print(
        f"200/30 chunks={small_chunks}: fact in top-3={in_top3_fact}/12, "
        f"grounded answer contains fact={small_ans_fact}/12"
    )


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    run_client_demos()
    task2_classification()
    task3_extraction()
    task4_rag()


if __name__ == "__main__":
    main()