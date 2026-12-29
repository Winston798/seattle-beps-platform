"""ChromaDB retrieval (hybrid dense + BM25, RRF fusion, MMR de-duplication) and citation-enforced
answer generation with the hosted LLM."""
from __future__ import annotations

import json
import re
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.config import Settings, get_settings
from app.services.llm_client import HostedLLMClient, LLMUnavailable

_lock = threading.Lock()
_clients: dict[str, Any] = {}

ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"
CITATION_RE = re.compile(r"\[Source:\s*([^,\]]+?\.pdf)\s*,\s*p\.?\s*(\d+)\s*\]", re.IGNORECASE)
ALL_SOURCES = ("BEPS-Policy-Guide.pdf", "BEPS-GHGI-Targets.pdf", "EPA_BUM.pdf")

SYSTEM_PROMPT = f"""You are a compliance research assistant for the Seattle Building Emissions Performance Standard (BEPS)
and the U.S. EPA ENERGY STAR Building Upgrade Manual. Follow these rules strictly:
1. Answer ONLY with facts stated in the CONTEXT passages below. Never use outside knowledge, never guess numbers.
2. Every sentence that states a regulatory number, date, threshold, emissions factor, target, exemption, penalty
   or a retrofit step MUST end with a citation in exactly this format: [Source: <filename>, p.<page>]
   using the filename and page shown in the header of the passage you used. Cite only passages you were given.
3. If the CONTEXT does not contain the information needed (for example questions about other cities' laws,
   tax credits, incentives or numbers not present), reply with the single token {ABSTAIN_TOKEN} on the first
   line, followed by one short sentence explaining that the knowledge base has no evidence for it. Do not cite anything then.
4. If only part of the question is supported, answer the supported part with citations and explicitly say which part
   is not covered by the knowledge base (do not output {ABSTAIN_TOKEN} in that case).
5. When a passage contains an explicit enumerated or ordered list, keep exactly that order; prefer explicit text over
   figure labels. Passages ending with a "rendered row-wise" section restate the PDF table printed on that page.
6. Be concise and structured (short paragraphs or bullets). Always write the answer in English, even when the user writes in another language."""

@dataclass
class Passage:
    id: str
    text: str
    source: str
    page: int
    doc_title: str
    chunk_type: str
    score: float  # cosine similarity between query and passage embeddings
    page_end: int | None = None

    @property
    def pages(self) -> range:
        return range(self.page, (self.page_end or self.page) + 1)

    def as_dict(self) -> dict:
        return {"id": self.id, "source": self.source, "page": self.page, "page_end": self.page_end or self.page,
                "doc_title": self.doc_title, "chunk_type": self.chunk_type, "score": round(self.score, 4),
                "text": self.text}

# Chroma access
def _chroma_client(s: Settings):
    import chromadb

    key = f"{s.chroma_host}:{s.chroma_port}:{s.chroma_persist_dir}"
    with _lock:
        if key not in _clients:
            if s.chroma_host:
                _clients[key] = chromadb.HttpClient(host=s.chroma_host, port=s.chroma_port)
            else:
                _clients[key] = chromadb.PersistentClient(path=s.chroma_persist_dir)
        return _clients[key]

def get_collection(s: Settings | None = None):
    s = s or get_settings()
    return _chroma_client(s).get_or_create_collection(s.chroma_collection, metadata={"hnsw:space": "cosine"})

def reset_collection(s: Settings | None = None) -> None:
    s = s or get_settings()
    try:
        _chroma_client(s).delete_collection(s.chroma_collection)
    except Exception:
        pass
    _bm25_cache.clear()

def chroma_status(s: Settings | None = None) -> dict:
    s = s or get_settings()
    try:
        client = _chroma_client(s)
        client.heartbeat()
        return {"ok": True, "chunks": get_collection(s).count(), "mode": "http" if s.chroma_host else "embedded"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:200]}

# Lexical index
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9.\-/]*[a-z0-9]|[a-z0-9]")
_STOP = set("""a an the and or of to in on for by with as at from is are be been was were this that these those it its
which what when where who how why do does can could should would will may must not no than then there their into about
over under per each any all such other also more most""".split())

def _tokenize(text: str) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower().replace(",", ""))
    return [t for t in toks if t not in _STOP]

class BM25Index:
    """In-process Okapi BM25 over the Chroma collection (rebuilt whenever the collection size changes)."""

    def __init__(self, col, k1: float = 1.5, b: float = 0.75):
        data = col.get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.sources = [m["source"] for m in data["metadatas"]]
        self.docs = [Counter(_tokenize(d)) for d in data["documents"]]
        self.lens = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = float(self.lens.mean()) if len(self.lens) else 1.0
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: float(np.log(1 + (n - f + 0.5) / (f + 0.5))) for t, f in df.items()}
        self.k1, self.b = k1, b

    def search(self, query: str, top: int, sources: list[str] | None = None) -> list[str]:
        q = [t for t in set(_tokenize(query)) if t in self.idf]
        if not q:
            return []
        scores = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            if sources and self.sources[i] not in sources:
                continue
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
            scores[i] = sum(self.idf[t] * d[t] * (self.k1 + 1) / (d[t] + norm) for t in q if t in d)
        order = np.argsort(-scores)[:top]
        return [self.ids[i] for i in order if scores[i] > 0]

_bm25_cache: dict[str, BM25Index] = {}

def get_bm25(col) -> BM25Index:
    key = f"{col.name}:{col.count()}"
    with _lock:
        if key not in _bm25_cache:
            _bm25_cache.clear()
            _bm25_cache[key] = BM25Index(col)
        return _bm25_cache[key]

# MMR
def _mmr_rank(pool: list[dict], k: int, lam: float) -> list[int]:
    """MMR over a pre-ranked candidate pool: relevance decays with the fused rank, redundancy is the
    cosine similarity between candidate passages."""
    n = len(pool)
    if n == 0:
        return []
    rel = np.array([1.0 - i / n for i in range(n)])
    embs = np.array([c["emb"] for c in pool])
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
    sim = embs @ embs.T
    chosen = [0]
    while len(chosen) < min(k, n):
        rest = [i for i in range(n) if i not in chosen]
        scores = [lam * rel[i] - (1 - lam) * max(sim[i, j] for j in chosen) for i in rest]
        chosen.append(rest[int(np.argmax(scores))])
    return chosen

# Engine
class RagEngine:
    RRF_K = 60

    def __init__(self, settings: Settings | None = None, llm: HostedLLMClient | None = None):
        self.s = settings or get_settings()
        self.llm = llm or HostedLLMClient(self.s)

    def retrieve(self, query: str, k: int | None = None, use_mmr: bool = True,
                 sources: list[str] | None = None, mode: str = "hybrid") -> list[Passage]:
        """mode='hybrid': dense (embedding cosine) + BM25 fused by Reciprocal Rank Fusion, then MMR.
        mode='dense': embedding ranking only (evaluation baseline)."""
        k = k or self.s.rag_top_k
        fetch = max(self.s.rag_fetch_k, k)
        qvec = np.array(self.llm.embed([query])[0], dtype=float)
        col = get_collection(self.s)
        where = {"source": {"$in": sources}} if sources else None
        res = col.query(query_embeddings=[qvec.tolist()], n_results=fetch, where=where,
                        include=["documents", "metadatas", "distances", "embeddings"])
        if not res["ids"] or not res["ids"][0]:
            return []
        cands: dict[str, dict] = {}
        dense_rank: dict[str, int] = {}
        for i, cid in enumerate(res["ids"][0]):
            cands[cid] = {"id": cid, "doc": res["documents"][0][i], "meta": res["metadatas"][0][i],
                          "emb": np.array(res["embeddings"][0][i], dtype=float)}
            dense_rank[cid] = i + 1
        if mode == "hybrid":
            bm25_ids = get_bm25(col).search(query, fetch, sources)
            missing = [c for c in bm25_ids if c not in cands]
            if missing:
                got = col.get(ids=missing, include=["documents", "metadatas", "embeddings"])
                for i, cid in enumerate(got["ids"]):
                    cands[cid] = {"id": cid, "doc": got["documents"][i], "meta": got["metadatas"][i],
                                  "emb": np.array(got["embeddings"][i], dtype=float)}
            bm25_rank = {cid: r + 1 for r, cid in enumerate(bm25_ids)}
            miss = fetch * 3
            fused = {cid: 1 / (self.RRF_K + dense_rank.get(cid, miss)) + 1 / (self.RRF_K + bm25_rank.get(cid, miss))
                     for cid in cands}
            ranked = sorted(fused, key=fused.get, reverse=True)[:fetch]
        else:
            ranked = sorted(dense_rank, key=dense_rank.get)
        pool = [cands[c] for c in ranked]
        qn = qvec / (np.linalg.norm(qvec) + 1e-12)
        for c in pool:
            c["sim"] = float(c["emb"] @ qn / (np.linalg.norm(c["emb"]) + 1e-12))
        order = _mmr_rank(pool, k, self.s.rag_mmr_lambda) if use_mmr else list(range(min(k, len(pool))))
        out = [Passage(pool[i]["id"], pool[i]["doc"], pool[i]["meta"]["source"], int(pool[i]["meta"]["page"]),
                       pool[i]["meta"]["doc_title"], pool[i]["meta"].get("chunk_type", "text"), pool[i]["sim"],
                       int(pool[i]["meta"].get("page_end", pool[i]["meta"]["page"]))) for i in order]
        if mode == "hybrid":
            out = [self._expand_with_next(p, pool[i]["meta"], col) for p, i in zip(out, order)]
        return out

    @staticmethod
    def _expand_with_next(p: Passage, meta: dict, col) -> Passage:
        """Context-window expansion: append the continuation chunk (same text stream, next chunk_index) so that
        a list cut by the 800-char splitter (e.g. stage 5 of the EPA staged approach) reaches the LLM."""
        if p.chunk_type != "text":
            return p
        try:
            r = col.get(where={"$and": [{"source": p.source}, {"chunk_index": int(meta["chunk_index"]) + 1},
                                        {"page": {"$gte": p.page}}, {"page": {"$lte": (p.page_end or p.page) + 1}}]},
                        include=["documents", "metadatas"], limit=1)
        except Exception:
            return p
        if not r["ids"]:
            return p
        nxt, nmeta = r["documents"][0], r["metadatas"][0]
        # drop the overlap shared with the current chunk
        tail = p.text[-150:]
        cut = nxt.find(tail[-60:]) if tail else -1
        addition = nxt[cut + 60:] if cut >= 0 else nxt
        return Passage(p.id, p.text + "\n" + addition.lstrip(), p.source, p.page, p.doc_title, p.chunk_type, p.score,
                       max(p.page_end or p.page, int(nmeta.get("page_end", nmeta["page"]))))

    QUERY_PLAN_PROMPT = """Rewrite the user's question into standalone English search queries for a knowledge base made of
three PDFs: (1) Seattle BEPS policy guide (coverage, timeline by building size, compliance paths, exemptions, key terms),
(2) BEPS GHGI targets & GHG emissions factors tables, (3) EPA ENERGY STAR Building Upgrade Manual (retrofit stages and
technologies). Return JSON {"queries": [...]} with ONE query per distinct information need (1 to 3 queries).
Use a single query when the question has a single information need."""

    def plan_queries(self, question: str) -> list[str]:
        try:
            raw = self.llm.chat([{"role": "system", "content": self.QUERY_PLAN_PROMPT},
                                 {"role": "user", "content": question}], temperature=0.1, max_tokens=300, json_mode=True)
            m = re.search(r"\{.*\}", raw, re.S)
            qs = [q.strip() for q in json.loads(m.group(0)).get("queries", []) if isinstance(q, str) and q.strip()]
            return qs[:3] or [question]
        except Exception:
            return [question]

    def retrieve_multi(self, question: str, k: int | None = None) -> tuple[list[Passage], list[str]]:
        """Multi-query retrieval (RAG-Fusion style): the ORIGINAL question is always one retrieval list, plus one
        list per decomposed sub-query; lists are merged round-robin (deduplicated), original first, up to k.
        Keeping the original guards against a sub-query rewrite that drifts away from the evidence page."""
        k = k or self.s.rag_top_k
        queries = self.plan_queries(question)
        if len(queries) <= 1:
            return self.retrieve(question, k=k), queries
        per = [self.retrieve(question, k=k)] + [self.retrieve(q, k=k) for q in queries]
        merged, seen = [], set()
        for rank in range(k):
            for lst in per:
                if rank < len(lst) and lst[rank].id not in seen and len(merged) < k:
                    merged.append(lst[rank])
                    seen.add(lst[rank].id)
        return merged, queries

    @staticmethod
    def format_context(passages: list[Passage]) -> str:
        def hdr(p: Passage) -> str:
            if p.page_end and p.page_end != p.page:
                return (f"[Source: {p.source}, p.{p.page}] (passage runs from p.{p.page} to p.{p.page_end}; "
                        f"cite p.{p.page_end} for content after the page break)")
            return f"[Source: {p.source}, p.{p.page}]"
        return "\n\n".join(f"### Passage {i + 1}: {hdr(p)} ({p.doc_title})\n{p.text}" for i, p in enumerate(passages))

    @staticmethod
    def validate_citations(answer: str, passages: list[Passage]) -> tuple[list[dict], list[dict]]:
        """Split citations found in the answer into valid (pointing to a retrieved passage) and hallucinated."""
        allowed = {(p.source.lower(), pg): p for p in passages for pg in p.pages}
        valid, bad, seen = [], [], set()
        for src, page in CITATION_RE.findall(answer):
            key = (src.strip().lower(), int(page))
            if key in seen:
                continue
            seen.add(key)
            p = allowed.get(key)
            if p:
                valid.append({"source": p.source, "page": int(page), "doc_title": p.doc_title,
                              "snippet": p.text[:700], "score": round(p.score, 4)})
            else:
                bad.append({"source": src.strip(), "page": int(page)})
        return valid, bad

    def answer(self, question: str, k: int | None = None, use_mmr: bool = True,
               extra_instructions: str | None = None, passages: list[Passage] | None = None) -> dict:
        queries = [question]
        if passages is None:
            passages, queries = self.retrieve_multi(question, k=k)
        user = f"CONTEXT:\n{self.format_context(passages)}\n\nQUESTION: {question}\n\nAnswer in English, whatever language the question is in."
        if extra_instructions:
            user += f"\n\nADDITIONAL INSTRUCTIONS: {extra_instructions}"
        raw = self.llm.chat([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
                            temperature=0.1, max_tokens=1800)
        citations, hallucinated = self.validate_citations(raw, passages)
        has_token = ABSTAIN_TOKEN in raw.upper()
        abstained = has_token and not citations  # token + cited content = partial answer, not a refusal
        answer = re.sub(ABSTAIN_TOKEN, "", raw, flags=re.IGNORECASE).strip()
        if abstained:
            answer = answer or "The knowledge base contains no evidence to answer this question."
        for h in hallucinated:  # never show a citation that does not point to retrieved evidence
            answer = re.sub(rf"\[Source:\s*{re.escape(h['source'])}\s*,\s*p\.?\s*{h['page']}\s*\]",
                            "[citation removed: not in retrieved evidence]", answer, flags=re.IGNORECASE)
        return {"question": question, "answer": answer, "abstained": abstained,
                "partial": bool(has_token and citations), "citations": citations,
                "hallucinated_citations": hallucinated, "search_queries": queries,
                "retrieved": [p.as_dict() | {"text": p.text[:500]} for p in passages]}

__all__ = ["RagEngine", "Passage", "LLMUnavailable", "get_collection", "reset_collection", "chroma_status",
           "ABSTAIN_TOKEN", "ALL_SOURCES"]
