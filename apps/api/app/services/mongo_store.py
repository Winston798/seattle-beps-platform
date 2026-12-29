"""MongoDB persistence: `interactions` (every /agent call) and `compliance_audits` (audit tickets)."""
from __future__ import annotations

import datetime as dt
import secrets
import threading
from typing import Any

from pymongo import DESCENDING, MongoClient

from app.config import Settings, get_settings

COMPLIANCE_STATUSES = ("COMPLIANT", "BORDERLINE_REVIEW", "NON_COMPLIANT_ACTION_REQUIRED")

def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)

def _clean(doc: dict | None) -> dict | None:
    if doc is None:
        return None
    doc = dict(doc)
    doc.pop("_id", None)
    for k, v in list(doc.items()):
        if isinstance(v, dt.datetime):
            doc[k] = v.isoformat()
    return doc

class MongoStore:
    def __init__(self, settings: Settings | None = None, client: Any | None = None):
        self.s = settings or get_settings()
        self.client = client or MongoClient(self.s.mongo_uri, serverSelectionTimeoutMS=2000, tz_aware=True)
        self.db = self.client[self.s.mongo_db]
        self.interactions = self.db["interactions"]
        self.audits = self.db["compliance_audits"]
        self._indexed = False

    def ensure_indexes(self) -> None:
        if self._indexed:
            return
        self.audits.create_index("audit_id", unique=True)
        self.audits.create_index([("created_at", DESCENDING)])
        self.audits.create_index("compliance_status")
        self.interactions.create_index("interaction_id", unique=True)
        self.interactions.create_index([("created_at", DESCENDING)])
        self._indexed = True

    def ping(self) -> dict:
        try:
            self.client.admin.command("ping")
            return {"ok": True, "audits": self.audits.estimated_document_count(),
                    "interactions": self.interactions.estimated_document_count()}
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:200]}

    # Audits
    def insert_audit(self, audit: dict) -> dict:
        self.ensure_indexes()
        if audit.get("compliance_status") not in COMPLIANCE_STATUSES:
            raise ValueError(f"invalid compliance_status {audit.get('compliance_status')}")
        audit_id = f"AUD-{_now():%Y%m%d}-{secrets.token_hex(3).upper()}"
        doc = {"audit_id": audit_id, "created_at": _now(), **audit}
        self.audits.insert_one(doc)
        return {"audit_id": audit_id, "compliance_status": audit["compliance_status"]}

    def update_audit(self, audit_id: str, fields: dict) -> bool:
        """Attach narrative fields (summary, citations) to an existing ticket. The status is immutable."""
        fields = {k: v for k, v in fields.items() if k not in ("audit_id", "created_at", "compliance_status")}
        res = self.audits.update_one({"audit_id": audit_id}, {"$set": {**fields, "updated_at": _now()}})
        return res.matched_count == 1

    def list_audits(self, status: str | None = None, limit: int = 50, skip: int = 0) -> list[dict]:
        q = {"compliance_status": status} if status else {}
        cur = self.audits.find(q).sort("created_at", DESCENDING).skip(skip).limit(limit)
        return [_clean(d) for d in cur]

    def get_audit(self, audit_id: str) -> dict | None:
        return _clean(self.audits.find_one({"audit_id": audit_id}))

    def audit_status_counts(self) -> dict[str, int]:
        out = {s: 0 for s in COMPLIANCE_STATUSES}
        for row in self.audits.aggregate([{"$group": {"_id": "$compliance_status", "n": {"$sum": 1}}}]):
            out[row["_id"]] = row["n"]
        return out

    # Interactions
    def insert_interaction(self, record: dict) -> str:
        self.ensure_indexes()
        interaction_id = record.get("interaction_id") or f"INT-{_now():%Y%m%d%H%M%S}-{secrets.token_hex(3)}"
        self.interactions.insert_one({"interaction_id": interaction_id, "created_at": _now(), **record})
        return interaction_id

    def list_interactions(self, limit: int = 50, skip: int = 0) -> list[dict]:
        cur = self.interactions.find({}).sort("created_at", DESCENDING).skip(skip).limit(limit)
        return [_clean(d) for d in cur]

_store: MongoStore | None = None
_lock = threading.Lock()

def get_store() -> MongoStore:
    global _store
    with _lock:
        if _store is None:
            _store = MongoStore()
        return _store

def set_store(store: MongoStore) -> None:
    """Test hook (e.g. mongomock)."""
    global _store
    _store = store
