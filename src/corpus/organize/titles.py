"""Title vs body: decide how much a document's title should count when placing it (design section 8.2)."""

from __future__ import annotations

import math
import re

import numpy as np

from .embed import Embedder, _normalize
from .types import DocFeatures, TitleMode

_DATE = r"(\d{4}[-_. /]\d{1,2}[-_. /]\d{1,2}|\d{1,2}[-_. /]\d{1,2}[-_. /]\d{2,4}|\d{8})"
_JUNK_PATTERNS = [
    rf"^{_DATE}$",
    rf"^{_DATE}[ _-]*(daily|note|notes|journal|log)?$",
    r"^(untitled|new note|new document|note|notes|document|doc|draft|todo|to do|misc|scratch|temp|test)"
    r"[ _-]*(\(?\d+\)?)?$",
    r"^(document|doc|scan|img|image|photo|screenshot|file|page|copy of|untitled)[ _-]*\d+.*$",
    r"^(meeting|meeting notes|notes from meeting|call notes|daily note|daily)[ _-]*(\(?\d+\)?)?$",
    r"^microsoft (word|powerpoint|excel) - .*$",
    r"^[0-9a-f]{8,}$",  # hashes and ids
    r"^[\W\d_]+$",  # only digits and punctuation
    r"^(final|final final|v\d+|version \d+)$",
]
_JUNK = [re.compile(p, re.IGNORECASE) for p in _JUNK_PATTERNS]
_STRIP_EXT = re.compile(r"\.(md|markdown|txt|docx?|pdf|html?|rtf|odt)$", re.IGNORECASE)
_STRIP_VERSION = re.compile(r"([ _-]*(v\d+|final|copy|\(\d+\)))+$", re.IGNORECASE)


def normalize_title(title: str) -> str:
    t = _STRIP_EXT.sub("", (title or "").strip())
    t = re.sub(r"^(re|fwd?|fw)\s*:\s*", "", t, flags=re.IGNORECASE)
    return t.strip()


def is_junk_title(title: str) -> bool:
    """True when a title carries no information about content: default names, bare dates, ids."""
    t = normalize_title(title)
    if len(t) < 3:
        return True
    core = re.sub(r"^copy of\s+", "", t, flags=re.IGNORECASE)
    stripped = _STRIP_VERSION.sub("", core).strip()
    if not stripped:  # nothing left but version words: "final_v2", "copy (3)"
        return True
    return any(p.match(stripped) for p in _JUNK)


def self_retrieval(title_vecs: np.ndarray, body_vecs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Score in [0, 1]: how well each title finds its own body among all bodies.

    s = 1 - log(r) / log(N), where r is the rank of the document's own body when its title is the
    query. Works with any embedding model and needs no labels. Documents with mask False get 0.
    """
    n = body_vecs.shape[0]
    scores = np.zeros(n, dtype=np.float32)
    if n <= 1:
        scores[mask] = 1.0
        return scores
    idx = np.flatnonzero(mask)
    for start in range(0, len(idx), 1024):
        chunk = idx[start : start + 1024]
        sims = title_vecs[chunk] @ body_vecs.T  # (c, n)
        own = sims[np.arange(len(chunk)), chunk]
        rank = 1 + (sims > own[:, None]).sum(axis=1)
        scores[chunk] = 1.0 - np.log(rank) / math.log(n)
    return scores


def section_weights(doc: DocFeatures) -> np.ndarray:
    w = np.array([max(1, len(s.text.split())) for s in doc.sections], dtype=np.float32)
    return w / w.sum() if len(w) else w


def doc_vectors(
    docs: list[DocFeatures], embedder: Embedder, mode: TitleMode, title_weight: float
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """Build one vector per document plus per-section vectors.

    Returns (doc_vecs, section_vecs_per_doc, info) where info holds per-document gate, self-retrieval
    score and the title weight actually used, for placement reasons and evaluation.
    """
    n = len(docs)
    gate = np.array([not is_junk_title(d.title) for d in docs])

    # Section vectors -> body vector (length-weighted mean).
    flat, owner = [], []
    for i, d in enumerate(docs):
        for s in d.sections:
            flat.append(s.text)
            owner.append(i)
    flat_vecs = embedder.embed(flat) if flat else np.zeros((0, 1), dtype=np.float32)
    dim = flat_vecs.shape[1] if len(flat) else embedder.embed(["x"]).shape[1]
    section_vecs: list[np.ndarray] = []
    body = np.zeros((n, dim), dtype=np.float32)
    pos = 0
    for i, d in enumerate(docs):
        k = len(d.sections)
        sv = flat_vecs[pos : pos + k] if k else np.zeros((0, dim), dtype=np.float32)
        pos += k
        section_vecs.append(sv)
        if k:
            body[i] = (section_weights(d)[:, None] * sv).sum(axis=0)
    body = _normalize(body)

    titles = [normalize_title(d.title) for d in docs]
    title_vecs = embedder.embed(titles) if n else body
    alpha = np.zeros(n, dtype=np.float32)
    s = np.zeros(n, dtype=np.float32)

    if mode == "body":
        vecs = body
    elif mode in ("concat", "gated_concat"):
        use_title = np.ones(n, bool) if mode == "concat" else gate
        texts = [
            (normalize_title(d.title) + "\n\n" + d.body) if use_title[i] else d.body for i, d in enumerate(docs)
        ]
        vecs = embedder.embed(texts)
    elif mode == "blend":
        s = self_retrieval(title_vecs, body, gate)
        alpha = (title_weight * gate * s).astype(np.float32)
        # A document with an empty body falls back to its title if the title is informative.
        empty = ~body.any(axis=1)
        alpha[empty & gate] = 1.0
        vecs = _normalize(alpha[:, None] * title_vecs + (1 - alpha[:, None]) * body)
    else:
        raise ValueError(f"unknown title mode: {mode}")

    info = {"gate": gate, "self_retrieval": s, "alpha": alpha}
    return vecs.astype(np.float32), section_vecs, info
