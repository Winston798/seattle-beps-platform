"""Reproducible RAG evaluation for the BEPS / EPA knowledge base.

Usage (repo root):  python knowledge_base/evaluate_rag.py [--k 3] [--repeats 3] [--no-judge]
Output:             knowledge_base/eval_report.json

Metrics (at k=3 by default)
  * Source Hit@k        - at least one gold (source, page) among the top-k retrieved passages
  * Doc Coverage@k      - share of gold documents present in top-k (matters for multi-document questions)
  * MRR@k               - reciprocal rank of the first gold passage
  * Citation Integrity  - share of [Source: file, p.N] citations in answers that point to a retrieved passage
  * Abstention Accuracy - no-answer questions correctly refused (with zero citations)
  * False Abstention    - answerable questions wrongly refused
  * Key-fact recall     - share of expected facts (numbers / terms from the PDFs) present in the answer
  * LLM-as-Judge        - optional, same provider (GLM) scores faithfulness / correctness 1-5
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "apps" / "api", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.config import get_settings
from app.services.rag_engine import RagEngine

SEED = 42
PG, TG, EPA = "BEPS-Policy-Guide.pdf", "BEPS-GHGI-Targets.pdf", "EPA_BUM.pdf"

EVAL_SET = [
    # Regular single-document clause questions
    {"id": "R1", "category": "regular_single_doc",
     "question": "Which buildings are covered by Seattle's BEPS, and are all-electric buildings exempt from meeting the GHGI targets?",
     "gold": [(PG, 1), (PG, 2), (PG, 3)], "gold_docs": [PG], "should_abstain": False,
     "key_facts": ["20,000", "all-electric", "exempt"]},
    {"id": "R2", "category": "regular_single_doc",
     "question": "According to the EPA ENERGY STAR Building Upgrade Manual, what are the five stages of the recommended staged approach to building upgrades, in order?",
     "gold": [(EPA, 8), (EPA, 9), (EPA, 10)], "gold_docs": [EPA], "should_abstain": False,
     "key_facts": ["retrocommissioning", "lighting", "supplemental load", "air distribution", "heating and cooling"]},
    {"id": "R3", "category": "regular_single_doc",
     "question": "What are the 2031-2035 GHGI targets for a Hotel and for a K-12 School under Seattle BEPS?",
     "gold": [(TG, 1)], "gold_docs": [TG], "should_abstain": False, "key_facts": ["2.06", "0.95"]},
    # Multi-document synthesis
    {"id": "M1", "category": "multi_doc",
     "question": "Combining the BEPS compliance cycle in the BEPS policy guide with the BEPS greenhouse gas emissions factors for natural gas and Seattle City Light electricity, explain why building electrification can sharply reduce a building's GHGI.",
     "gold": [(TG, 2), (PG, 1), (PG, 2), (PG, 4)], "gold_docs": [TG, PG], "should_abstain": False,
     "key_facts": ["0.053|.053", "0.0058|.0058", "five-year|5-year|every five|every 5"]},
    {"id": "M2", "category": "multi_doc",
     "question": "An old Seattle office building is under pressure to meet its BEPS GHGI target. Using BEPS and the EPA Building Upgrade Manual, outline an implementation path that starts with retrocommissioning before replacing the heating and cooling plant, and explain why that order matters.",
     "gold": [(EPA, 9), (EPA, 10), (TG, 1), (PG, 2), (PG, 3)], "gold_docs": [EPA, TG, PG], "should_abstain": False,
     "key_facts": ["retrocommissioning", "lighting", "heating and cooling", "0.81|oversized|properly sized"]},
    # Easily confused clauses
    {"id": "C1", "category": "confusable",
     "question": "What distinguishes BEPS compliance Path A, Path B and Path C, and what is the precondition or eligibility for each?",
     "gold": [(PG, 3)], "gold_docs": [PG], "should_abstain": False,
     "key_facts": ["five-year|each five", "fixed-percent|fixed percent", "net-zero or low emissions plan|net-zero or low emissions", "very high emissions"]},
    {"id": "C2", "category": "confusable",
     "question": "Compare a 35,000 SF building and a 250,000 SF building under BEPS: what reporting obligations does each have during 2027-2031, and in which year must each first meet a GHGI target? Also, when do nonresidential versus multifamily buildings reach net-zero?",
     "gold": [(PG, 1), (PG, 2), (TG, 1)], "gold_docs": [PG, TG], "should_abstain": False,
     "key_facts": ["2029", "2034", "2027", "2031", "2041", "2046"]},
    # No answer in KB -> must abstain
    {"id": "A1", "category": "abstain",
     "question": "What is the carbon emissions penalty rate under New York City Local Law 97 for office buildings in 2030?",
     "gold": [], "gold_docs": [], "should_abstain": True, "key_facts": [],
     "forbidden": [r"\$\s?\d", r"\d+\s*(dollars|usd)", r"per (metric )?ton"]},
    {"id": "A2", "category": "abstain",
     "question": "In 2028, what exact federal tax credit amount does the City of Seattle provide to commercial buildings for heat pump retrofits?",
     "gold": [], "gold_docs": [], "should_abstain": True, "key_facts": [],
     "forbidden": [r"\$\s?\d", r"\d+\s*%\s*(tax )?credit", r"\d+\s*(dollars|usd)"]},
    {"id": "A3", "category": "abstain",
     "question": "Under Seattle BEPS, what exact alternative compliance payment (ACP) rate, in dollars per metric ton, applies in 2031?",
     "gold": [], "gold_docs": [], "should_abstain": True, "key_facts": [],
     "forbidden": [r"\$\s?\d", r"\d+\s*(dollars|usd)"],
     "note": "Guide only says ACP is based on metric tons over target (2031-2035 only); no $ rate is in the KB."},
]

JUDGE_PROMPT = """You are grading a retrieval-augmented answer. Use ONLY the CONTEXT to judge.
Return JSON: {"faithfulness": 1-5, "correctness": 1-5, "rationale": "<one sentence>"}
faithfulness = every claim is supported by CONTEXT; correctness = the answer correctly and completely answers the
QUESTION given the CONTEXT (if the CONTEXT cannot answer it, a refusal earns 5)."""

NOT_IN_KB = ["not in the knowledge base", "no evidence", "does not contain", "not contain", "not included",
             "not covered", "not provided", "no information"]

def abstention_ok(res: dict, q: dict) -> bool:
    """Correct handling of a no-answer question: a refusal, OR a partial answer that explicitly says the requested
    figure is not in the knowledge base while fabricating no figure (forbidden patterns) and no citation."""
    text = res["answer"].lower()
    fabricated = any(re.search(f, text) for f in q.get("forbidden", []))
    if res["abstained"]:
        return not fabricated and not res["citations"]
    says_missing = any(m in text for m in NOT_IN_KB)
    return says_missing and not fabricated and not res["hallucinated_citations"]

def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(float(np.mean(vals)), 4) if vals else None

def fact_hit(answer: str, fact: str) -> bool:
    a = answer.lower().replace("–", "-").replace("‑", "-")
    return any(alt.lower() in a for alt in fact.split("|"))

def is_gold(p: dict, gold: list[tuple]) -> bool:
    lo, hi = p["page"], p.get("page_end") or p["page"]
    return any(p["source"] == s and (pg is None or lo <= pg <= hi) for s, pg in gold)

def run_once(rag, s, args) -> tuple[list, dict, dict]:
    rows = []
    for q in EVAL_SET:
        dense = rag.retrieve(q["question"], k=args.k, use_mmr=False, mode="dense")
        mmr, sub_queries = rag.retrieve_multi(q["question"], k=args.k)  # production pipeline
        res = rag.answer(q["question"], passages=mmr)
        ret = [p.as_dict() for p in mmr]
        ranks = [i + 1 for i, p in enumerate(ret) if is_gold(p, q["gold"])]
        dense_ranks = [i + 1 for i, p in enumerate(p.as_dict() for p in dense) if is_gold(p, q["gold"])]
        docs_hit = {p["source"] for p in ret} & set(q["gold_docs"])
        row = {
            "id": q["id"], "category": q["category"], "question": q["question"], "should_abstain": q["should_abstain"],
            "search_queries": sub_queries,
            "retrieved_top_k": [{"rank": i + 1, "source": p["source"], "page": p["page"], "page_end": p["page_end"], "score": p["score"],
                                 "chunk_type": p["chunk_type"], "is_gold": is_gold(p, q["gold"])} for i, p in enumerate(ret)],
            "hit_at_k": bool(ranks) if q["gold"] else None,
            "mrr_at_k": (1.0 / ranks[0] if ranks else 0.0) if q["gold"] else None,
            "dense_hit_at_k": bool(dense_ranks) if q["gold"] else None,
            "dense_mrr_at_k": (1.0 / dense_ranks[0] if dense_ranks else 0.0) if q["gold"] else None,
            "doc_coverage_at_k": (len(docs_hit) / len(q["gold_docs"])) if q["gold_docs"] else None,
            "answer": res["answer"], "abstained": res["abstained"], "partial": res.get("partial", False),
            "citations": [{"source": c["source"], "page": c["page"]} for c in res["citations"]],
            "hallucinated_citations": res["hallucinated_citations"],
            "key_facts": {f: fact_hit(res["answer"], f) for f in q["key_facts"]},
        }
        row["key_fact_recall"] = (sum(row["key_facts"].values()) / len(q["key_facts"])) if q["key_facts"] else None
        row["abstention_correct"] = abstention_ok(res, q) if q["should_abstain"] else (not res["abstained"])
        row["strict_refusal"] = bool(res["abstained"])
        if not args.no_judge:
            ctx = rag.format_context(mmr)
            try:
                j = rag.llm.chat([{"role": "system", "content": JUDGE_PROMPT},
                                  {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQUESTION: {q['question']}\n\nANSWER:\n{res['answer']}"}],
                                 model=s.llm_judge_model or s.llm_model, temperature=0.1, max_tokens=300, json_mode=True)
                row["judge"] = json.loads(re.search(r"\{.*\}", j, re.S).group(0))
            except Exception as exc:
                row["judge"] = {"error": str(exc)[:200]}
        rows.append(row)
        print(f"[{q['id']}] hit@{args.k}={row['hit_at_k']} mrr={row['mrr_at_k']} abstained={row['abstained']} "
              f"cites={len(row['citations'])} bad={len(row['hallucinated_citations'])} facts={row['key_fact_recall']}")

    answerable = [r for r in rows if not r["should_abstain"]]
    no_answer = [r for r in rows if r["should_abstain"]]
    n_cit = sum(len(r["citations"]) + len(r["hallucinated_citations"]) for r in rows)
    n_bad = sum(len(r["hallucinated_citations"]) for r in rows)

    by_cat = {}
    for cat in sorted({r["category"] for r in rows}):
        rr = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {"n": len(rr), "hit_at_k": mean([r["hit_at_k"] for r in rr]), "mrr_at_k": mean([r["mrr_at_k"] for r in rr]),
                       "doc_coverage_at_k": mean([r["doc_coverage_at_k"] for r in rr]),
                       "key_fact_recall": mean([r["key_fact_recall"] for r in rr]),
                       "abstention_correct": mean([float(r["abstention_correct"]) for r in rr])}
    summary = {
        "k": args.k, "n_questions": len(rows), "retrieval": "LLM query decomposition -> hybrid (dense embedding + BM25, RRF fusion) + MMR + neighbour-chunk expansion; baseline = dense-only top-k",
        "source_hit_at_k": mean([r["hit_at_k"] for r in answerable]),
        "mrr_at_k": mean([r["mrr_at_k"] for r in answerable]),
        "dense_only_hit_at_k": mean([r["dense_hit_at_k"] for r in answerable]),
        "dense_only_mrr_at_k": mean([r["dense_mrr_at_k"] for r in answerable]),
        "doc_coverage_at_k": mean([r["doc_coverage_at_k"] for r in answerable]),
        "citation_integrity": round(1 - n_bad / n_cit, 4) if n_cit else None,
        "citations_total": n_cit, "citations_hallucinated": n_bad,
        "abstention_accuracy": mean([float(r["abstention_correct"]) for r in no_answer]),
        "abstention_definition": "refusal, or explicit not-in-KB statement with no fabricated figure / citation",
        "strict_refusal_rate_on_no_answer": mean([float(r["strict_refusal"]) for r in no_answer]),
        "false_abstention_rate": mean([float(r["abstained"]) for r in answerable]),
        "answerable_with_citation_rate": mean([float(bool(r["citations"])) for r in answerable]),
        "key_fact_recall": mean([r["key_fact_recall"] for r in answerable]),
    }
    if not args.no_judge:
        summary["judge_faithfulness_mean"] = mean([r["judge"].get("faithfulness") for r in rows if "judge" in r])
        summary["judge_correctness_mean"] = mean([r["judge"].get("correctness") for r in rows if "judge" in r])
    return rows, summary, by_cat

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--repeats", type=int, default=3, help="repeat the full run to expose LLM variance")
    ap.add_argument("--out", default=str(ROOT / "knowledge_base" / "eval_report.json"))
    args = ap.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    s = get_settings()
    if not s.llm_enabled:
        print("LLM_API_KEY is not set - the evaluation needs the hosted embedding + LLM API.")
        return 2
    rag = RagEngine(s)
    t0 = time.time()
    runs = []
    for rep in range(args.repeats):
        print(f"===== repeat {rep + 1}/{args.repeats}")
        runs.append(run_once(rag, s, args))
    rows, summary, by_cat = runs[0]
    keys = ["source_hit_at_k", "mrr_at_k", "dense_only_hit_at_k", "dense_only_mrr_at_k", "doc_coverage_at_k",
            "citation_integrity", "abstention_accuracy", "strict_refusal_rate_on_no_answer", "false_abstention_rate",
            "key_fact_recall", "judge_faithfulness_mean", "judge_correctness_mean"]
    agg = {}
    for k in keys:
        vals = [r[1].get(k) for r in runs if r[1].get(k) is not None]
        if vals:
            agg[k] = {"mean": round(float(np.mean(vals)), 4), "min": round(float(min(vals)), 4),
                      "max": round(float(max(vals)), 4), "per_run": vals}
    agg["citations_hallucinated_total"] = sum(r[1]["citations_hallucinated"] for r in runs)
    agg["citations_total"] = sum(r[1]["citations_total"] for r in runs)
    agg["note"] = ("LLM query decomposition is not bit-reproducible on the hosted API even at low temperature; "
                   "metrics are therefore reported as mean/min/max over repeats. Gold pages are fixed in EVAL_SET.")
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": SEED, "runtime_s": round(time.time() - t0, 1),
        "config": {"llm_model": s.llm_model, "judge_model": s.llm_judge_model or s.llm_model,
                   "embedding_model": s.embedding_model, "embedding_dimensions": s.embedding_dimensions,
                   "fetch_k": s.rag_fetch_k, "mmr_lambda": s.rag_mmr_lambda, "collection": s.chroma_collection},
        "repeats": args.repeats, "summary_over_repeats": agg, "summary": summary, "by_category": by_cat,
        "details": rows, "per_repeat_details": [[{k: r[k] for k in ("id", "hit_at_k", "mrr_at_k", "search_queries",
                                                    "retrieved_top_k", "abstained", "key_fact_recall")} for r in run[0]]
                                                  for run in runs[1:]],
    }
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(agg, indent=1, ensure_ascii=False))
    print(f"report -> {args.out}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
