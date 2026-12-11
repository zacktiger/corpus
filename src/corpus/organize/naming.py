"""Folder names from class-based TF-IDF keywords (no LLM needed).

For a set of sibling folders, a term scores high in one folder when it is frequent there and rare
across the siblings:  w(t, c) = tf(t, c) / len(c) * log(1 + A / f(t)),  A = mean words per folder.
"""

from __future__ import annotations

import re

import numpy as np
from scipy import sparse

MAX_NAME = 40
_EXTRA_STOP = {
    "just", "like", "also", "really", "thing", "things", "make", "made", "know", "think", "want",
    "going", "good", "new", "use", "used", "using", "way", "does", "did", "don", "didn", "doesn",
    "isn", "wasn", "ve", "ll", "re", "edu", "com", "org", "www", "http", "https", "html", "writes",
    "article", "wrote", "said", "say", "says", "people", "time", "year", "years", "day", "days",
    "lot", "need", "right", "sure", "let", "got", "get", "gets", "work", "works", "point",
}


class Vocabulary:
    """Term counts per document, computed once and summed per folder."""

    def __init__(self, texts: list[str]):
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

        stop = list(ENGLISH_STOP_WORDS | _EXTRA_STOP)
        min_df = 2 if len(texts) >= 20 else 1
        self.vec = CountVectorizer(
            stop_words=stop,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b",
            lowercase=True,
            min_df=min_df,
            max_df=0.5 if len(texts) >= 20 else 1.0,
            max_features=50_000,
        )
        try:
            self.counts = self.vec.fit_transform(texts).tocsr().astype(np.float64)
            self.terms = np.array(self.vec.get_feature_names_out())
        except ValueError:  # empty vocabulary
            self.counts = sparse.csr_matrix((len(texts), 0))
            self.terms = np.array([], dtype=object)

    def folder_counts(self, doc_groups: list[np.ndarray]) -> sparse.csr_matrix:
        rows = []
        for g in doc_groups:
            rows.append(sparse.csr_matrix(self.counts[g].sum(axis=0)) if len(g) else
                        sparse.csr_matrix((1, self.counts.shape[1])))
        return sparse.vstack(rows).tocsr() if rows else sparse.csr_matrix((0, self.counts.shape[1]))


def ctfidf_keywords(vocab: Vocabulary, doc_groups: list[np.ndarray], top: int = 6,
                    exclude: list[set[str]] | None = None) -> list[list[str]]:
    if vocab.counts.shape[1] == 0:
        return [[] for _ in doc_groups]
    tf = vocab.folder_counts(doc_groups).toarray()
    lens = tf.sum(axis=1, keepdims=True)
    lens[lens == 0] = 1
    f_t = tf.sum(axis=0)
    a = max(tf.sum() / max(len(doc_groups), 1), 1.0)
    idf = np.log1p(a / np.maximum(f_t, 1))
    w = (tf / lens) * idf
    out = []
    for i in range(len(doc_groups)):
        order = np.argsort(-w[i], kind="stable")
        ex = exclude[i] if exclude else set()
        kws = [str(vocab.terms[j]) for j in order[: top * 4] if w[i, j] > 0 and vocab.terms[j] not in ex]
        out.append(kws[:top])
    return out


def name_from_keywords(keywords: list[str], taken: set[str], k: int = 3) -> str:
    """'Orbit, Launch, Nasa' style name: Title Case, at most MAX_NAME characters, unique among siblings."""
    if not keywords:
        base = "Misc"
    else:
        chosen: list[str] = []
        for kw in keywords:
            cand = ", ".join(w.title() for w in chosen + [kw])
            if len(cand) > MAX_NAME:
                break
            chosen.append(kw)
            if len(chosen) >= k and ", ".join(w.title() for w in chosen) not in taken:
                break
        base = ", ".join(w.title() for w in chosen) or keywords[0].title()[:MAX_NAME]
    name, i = base, 2
    while name.lower() in {t.lower() for t in taken}:
        suffix = f" ({i})"
        name = base[: MAX_NAME - len(suffix)] + suffix
        i += 1
    return name


_ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def safe_name(name: str) -> str:
    """Strip characters Windows forbids in file and folder names."""
    s = _ILLEGAL.sub("", name).strip().rstrip(".")
    return s[:MAX_NAME] or "Untitled"
