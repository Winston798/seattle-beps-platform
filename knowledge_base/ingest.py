"""Parse the 3 official PDFs, chunk them (table-preserving), embed with the hosted Embedding
API and write them idempotently into ChromaDB.

Usage (from repo root):
    python knowledge_base/ingest.py            # ingest if the collection is empty / stale
    python knowledge_base/ingest.py --force    # drop & rebuild
    python knowledge_base/ingest.py --dry-run  # parse + chunk only, print stats (no API calls)

Chunking rules
  * running headers / footers (lines repeated across many pages at the page top/bottom) are removed
  * normal prose: RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
  * table pages (BEPS-GHGI-Targets.pdf, the BEPS timeline / GHGIT figure pages, numeric-dense
    pages of the EPA manual) are kept as ONE chunk per page so that a building activity type is
    never separated from its year / limit values. For the GHGI target table and the size-tier
    timeline, a row-wise rendering parsed from the very same PDF text is appended to the chunk.
Each chunk carries metadata: source, page (1-based PDF page), doc_title, chunk_type, chunk_index.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "apps" / "api", ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import fitz  # pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOC_TITLES = {
    "BEPS-Policy-Guide.pdf": "Understanding BEPS: A Guide to Seattle's Building Emissions Performance Standard (City of Seattle OSE)",
    "BEPS-GHGI-Targets.pdf": "BEPS GHGI Targets & GHG Emissions Factors - January 2026 (City of Seattle OSE)",
    "EPA_BUM.pdf": "ENERGY STAR Building Upgrade Manual, 2008 Edition (U.S. EPA)",
}
# pages (1-based) that are tables / figures and must stay whole
FORCED_TABLE_PAGES = {"BEPS-GHGI-Targets.pdf": {1, 2}, "BEPS-Policy-Guide.pdf": {1, 2}}
CHUNK_SIZE, CHUNK_OVERLAP = 800, 150
INGEST_VERSION = "v4"
NUM_RE = re.compile(r"^[\s≥≤<>~–\-.,%$()\d]+$")

@dataclass
class Chunk:
    text: str
    meta: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        key = f"{INGEST_VERSION}|{self.meta['source']}|{self.meta['page']}|{self.meta['chunk_index']}|{self.text}"
        return hashlib.sha1(key.encode("utf-8")).hexdigest()

# Cleaning
def _norm(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip())

def detect_running_lines(pages: list[list[str]], min_share: float = 0.08) -> set[str]:
    """Lines (digit-normalised) that recur at the top/bottom of many pages."""
    cnt: collections.Counter[str] = collections.Counter()
    for lines in pages:
        edge = [l for l in lines if l.strip()]
        edge = edge[:3] + edge[-3:]
        cnt.update({_norm(l) for l in edge if len(l.strip()) < 70})
    n = max(len(pages), 1)
    return {l for l, c in cnt.items() if c / n >= min_share and c >= 2}

def clean_page(lines: list[str], running: set[str]) -> str:
    nonempty = [i for i, l in enumerate(lines) if l.strip()]
    edge_idx = set(nonempty[:3] + nonempty[-3:])
    kept = [l for i, l in enumerate(lines) if not (i in edge_idx and _norm(l) in running)]
    text = "\n".join(kept)
    text = text.replace("\t", " ").replace("ﬃ", "ffi").replace("ﬀ", "ff").replace("ﬁ", "fi").replace("ﬂ", "fl").replace("\x18", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)  # de-hyphenate line breaks
    text = re.sub(r"[  ]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()

def is_numeric_dense(text: str) -> bool:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) < 15:
        return False
    numeric = sum(1 for l in lines if NUM_RE.match(l))
    return numeric / len(lines) > 0.35

# Table renderers
def render_ghgit_rows(text: str) -> str:
    """Re-render the GHGIT table (activity type followed by 4 interval values) row-wise."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    rows = []
    for i in range(len(lines) - 4):
        name = lines[i]
        vals = lines[i + 1:i + 5]
        if not NUM_RE.match(name) and all(re.fullmatch(r"\d+\.\d{2}", v) for v in vals):
            clean_name = re.sub(r"(\D)[\d,]+$", r"\1", name).strip()  # drop footnote marks
            rows.append(f"- {clean_name}: 2031-2035 = {vals[0]}; 2036-2040 = {vals[1]}; "
                        f"2041-2045 = {vals[2]}; 2046-2050 = {vals[3]} (kgCO2e/SF/yr)")
    if not rows:
        return ""
    return ("GHGIT table rendered row-wise (Building Activity Type: target by compliance interval):\n"
            + "\n".join(rows))

def render_timeline_rows(text: str) -> str:
    """Re-render the BEPS compliance timeline (building size tier followed by 5 years)."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    rows = []
    i = 0
    while i < len(lines) - 5:
        label = lines[i]
        years = lines[i + 1:i + 6]
        if all(re.fullmatch(r"20\d\d", y) for y in years) and not re.fullmatch(r"20\d\d", label):
            if label.lower().startswith(("building portfolios", "connected buildings")):
                label = "Building portfolios, district campus, and connected buildings"
            rows.append(f"- {label} SF: Benchmarking Verification and GHG Report due by Oct. 1, {years[0]} "
                        f"(2027-2030 interval); Meet GHGI Target + Benchmarking Verification + GHG Report "
                        f"due by Oct. 1 of {years[1]}, {years[2]}, {years[3]}, {years[4]}")
            i += 6
        else:
            i += 1
    for r_i, r in enumerate(rows):
        rows[r_i] = r.replace("Building portfolios, district campus, and connected buildings SF",
                              "Building portfolios, district campus, and connected buildings")
    if not rows:
        return ""
    return "BEPS compliance timeline by building size rendered row-wise:\n" + "\n".join(rows)

# Main parsing
def parse_documents(docs_dir: Path) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                              separators=["\n\n", "\n", ". ", " ", ""])
    chunks: list[Chunk] = []
    for source, title in DOC_TITLES.items():
        path = docs_dir / source
        if not path.exists():
            raise FileNotFoundError(f"{path} missing - run data/scripts/fetch_assets.py first")
        with fitz.open(path) as doc:
            raw_pages = [p.get_text().splitlines() for p in doc]
        running = detect_running_lines(raw_pages) if len(raw_pages) > 5 else set()
        # prose of consecutive non-table pages is split as ONE stream so that a list continuing on the
        # next page stays together; each chunk records the page it starts on and the page it ends on.
        stream, offsets = "", []  # offsets: (start_char, page)

        def flush():
            nonlocal stream, offsets
            if not stream:
                return
            cursor = 0
            for idx, piece in enumerate(splitter.split_text(stream)):
                start = stream.find(piece[:80], max(0, cursor - CHUNK_OVERLAP - 5))
                start = start if start >= 0 else cursor
                cursor = start + len(piece)
                p_start = max(pg for off, pg in offsets if off <= start)
                p_end = max(pg for off, pg in offsets if off <= max(start, cursor - 1))
                if len(piece.strip()) >= 60:
                    chunks.append(Chunk(piece, {"source": source, "page": p_start, "page_end": p_end,
                                                "doc_title": title, "chunk_type": "text", "chunk_index": idx}))
            stream, offsets = "", []

        for pno, lines in enumerate(raw_pages, start=1):
            text = clean_page(lines, running)
            if len(text) < 40:
                continue
            forced = pno in FORCED_TABLE_PAGES.get(source, set())
            if forced or (is_numeric_dense(text) and len(text) <= 6000):
                flush()
                extra = render_ghgit_rows(text) if source == "BEPS-GHGI-Targets.pdf" else ""
                if source == "BEPS-Policy-Guide.pdf":
                    extra = render_timeline_rows(text)
                body = text + ("\n\n" + extra if extra else "")
                chunks.append(Chunk(body, {"source": source, "page": pno, "page_end": pno, "doc_title": title,
                                           "chunk_type": "table_page", "chunk_index": 0}))
            else:
                offsets.append((len(stream), pno))
                stream += text + "\n\n"
        flush()
    return chunks

def embedding_text(c: Chunk) -> str:
    return f"[{c.meta['doc_title']} | page {c.meta['page']}]\n{c.text}"

def run_ingest(force: bool = False, settings=None, log=print) -> dict:
    """Idempotent ingest. Returns a summary dict. Safe to call on every API start."""
    from app.config import get_settings
    from app.services.llm_client import HostedLLMClient
    from app.services.rag_engine import get_collection, reset_collection

    s = settings or get_settings()
    chunks = parse_documents(Path(s.docs_dir))
    ids = [c.id for c in chunks]
    if force:
        reset_collection(s)
    col = get_collection(s)
    existing = set(col.get(ids=ids, include=[])["ids"]) if col.count() else set()
    stale = col.count() - len(existing)
    if stale > 0:  # chunks from an older parse -> rebuild for consistency
        log(f"[ingest] {stale} stale vectors found -> rebuilding collection")
        reset_collection(s)
        col = get_collection(s)
        existing = set()
    todo = [c for c in chunks if c.id not in existing]
    if not todo:
        log(f"[ingest] collection '{s.chroma_collection}' up to date ({col.count()} chunks) - nothing to do")
        return {"status": "up_to_date", "chunks": col.count()}
    log(f"[ingest] embedding {len(todo)} new chunks with {s.embedding_model} ...")
    client = HostedLLMClient(s)
    B = 64
    for i in range(0, len(todo), B):
        part = todo[i:i + B]
        vecs = client.embed([embedding_text(c) for c in part])
        col.upsert(ids=[c.id for c in part], embeddings=vecs, documents=[c.text for c in part],
                   metadatas=[c.meta for c in part])
        log(f"[ingest]   upserted {min(i + B, len(todo))}/{len(todo)}")
    summary = {"status": "ingested", "chunks": col.count(), "new": len(todo),
               "by_source": dict(collections.Counter(c.meta["source"] for c in chunks)),
               "table_pages": sum(1 for c in chunks if c.meta["chunk_type"] == "table_page")}
    log(f"[ingest] done: {json.dumps(summary)}")
    return summary

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        from app.config import get_settings
        chunks = parse_documents(Path(get_settings().docs_dir))
        by = collections.Counter((c.meta["source"], c.meta["chunk_type"]) for c in chunks)
        print(json.dumps({f"{k[0]}::{k[1]}": v for k, v in by.items()}, indent=1))
        for c in chunks:
            if c.meta["source"] != "EPA_BUM.pdf":
                print(f"\n----- {c.meta['source']} p.{c.meta['page']} [{c.meta['chunk_type']}] -----\n{c.text[-1500:]}")
        return 0
    run_ingest(force=args.force)
    return 0

if __name__ == "__main__":
    sys.exit(main())
