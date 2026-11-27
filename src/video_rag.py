"""Timestamp-preserving transcript chunking and Hybrid BM25 + TF-IDF RRF retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .youtube_loader import VideoDocument, build_timestamp_url, format_timestamp

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "in",
    "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "what", "when", "where", "which", "who", "why", "how", "can",
    "this", "these", "those", "they", "you", "your", "we", "our", "i", "about",
}


@dataclass(frozen=True)
class TranscriptChunk:
    """Indexed video transcript window with start/end timestamp metadata."""

    chunk_id: int
    video_id: str
    start_sec: float
    end_sec: float
    timestamp_label: str
    jump_url: str
    text: str


@dataclass(frozen=True)
class RetrievedVideoChunk:
    """Retrieved video transcript chunk with relevance scores."""

    chunk: TranscriptChunk
    score: float
    tfidf_score: float
    bm25_score: float


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower())
    if remove_stopwords:
        return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    return tokens


def chunk_video_transcript(
    video: VideoDocument,
    max_chars: int = 650,
    overlap_segments: int = 1,
) -> list[TranscriptChunk]:
    """Group timestamped segments into overlapping chunks preserving start/end timestamps."""
    if not video.segments:
        return []
    if max_chars < 120:
        raise ValueError("max_chars must be at least 120")

    chunks: list[TranscriptChunk] = []
    idx = 0
    chunk_num = 0
    segs = video.segments

    while idx < len(segs):
        buf: list[str] = []
        buf_len = 0
        start_sec = segs[idx].start_sec
        end_idx = idx

        while end_idx < len(segs):
            seg_text = segs[end_idx].text
            next_len = buf_len + len(seg_text) + (1 if buf else 0)
            if next_len > max_chars and buf:
                break
            buf.append(seg_text)
            buf_len = next_len
            end_idx += 1

        last_seg = segs[end_idx - 1]
        end_sec = last_seg.start_sec + last_seg.duration_sec
        chunk_num += 1
        chunks.append(
            TranscriptChunk(
                chunk_id=chunk_num,
                video_id=video.video_id,
                start_sec=start_sec,
                end_sec=end_sec,
                timestamp_label=f"{format_timestamp(start_sec)} - {format_timestamp(end_sec)}",
                jump_url=build_timestamp_url(video.video_id, start_sec),
                text=" ".join(buf).strip(),
            )
        )

        if end_idx >= len(segs):
            break
        advance = max(1, (end_idx - idx) - overlap_segments)
        idx += advance

    return chunks


class VideoHybridRetriever:
    """Hybrid BM25 + TF-IDF cosine retriever with Reciprocal Rank Fusion."""

    def __init__(self, chunks: Sequence[TranscriptChunk]) -> None:
        self.chunks = list(chunks)
        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix = None
        self._doc_tokens: list[list[str]] = []
        self._doc_freqs: Counter[str] = Counter()
        self._avg_len: float = 0.0
        self._build_index()

    def _build_index(self) -> None:
        if not self.chunks:
            return
        texts = [c.text for c in self.chunks]
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english" if len(texts) > 1 else None,
        )
        try:
            self._tfidf_matrix = self._vectorizer.fit_transform(texts)
        except ValueError:
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 1))
            self._tfidf_matrix = self._vectorizer.fit_transform(texts)

        self._doc_tokens = [tokenize(t, remove_stopwords=True) for t in texts]
        for toks in self._doc_tokens:
            for u_tok in set(toks):
                self._doc_freqs[u_tok] += 1
        self._avg_len = sum(len(t) for t in self._doc_tokens) / max(1, len(self._doc_tokens))

    def _bm25(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n_docs = len(self.chunks)
        scores = np.zeros(n_docs, dtype=float)
        if not query_tokens or n_docs == 0:
            return scores
        avg_len = max(self._avg_len, 1.0)
        for i, doc_toks in enumerate(self._doc_tokens):
            if not doc_toks:
                continue
            tf_map = Counter(doc_toks)
            doc_len = len(doc_toks)
            score = 0.0
            for q_tok in query_tokens:
                tf = tf_map.get(q_tok, 0)
                if tf == 0:
                    continue
                df = self._doc_freqs.get(q_tok, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (doc_len / avg_len))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            scores[i] = score
        return scores

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedVideoChunk]:
        if not self.chunks or not query.strip():
            return []

        assert self._vectorizer is not None and self._tfidf_matrix is not None
        q_vec = self._vectorizer.transform([query])
        tfidf_scores = cosine_similarity(q_vec, self._tfidf_matrix).flatten()

        q_toks = tokenize(query, remove_stopwords=True) or tokenize(query, remove_stopwords=False)
        bm25_raw = self._bm25(q_toks)
        max_bm25 = float(np.max(bm25_raw)) if len(bm25_raw) else 0.0
        bm25_norm = bm25_raw / max_bm25 if max_bm25 > 0 else bm25_raw

        indices = list(range(len(self.chunks)))
        tfidf_rank = {idx: r for r, idx in enumerate(sorted(indices, key=lambda i: tfidf_scores[i], reverse=True), 1)}
        bm25_rank = {idx: r for r, idx in enumerate(sorted(indices, key=lambda i: bm25_raw[i], reverse=True), 1)}

        scored: list[tuple[int, float]] = []
        for idx in indices:
            rrf = (1.0 / (60.0 + tfidf_rank[idx])) + (1.0 / (60.0 + bm25_rank[idx]))
            signal = 0.5 * float(tfidf_scores[idx]) + 0.5 * float(bm25_norm[idx])
            scored.append((idx, rrf + signal))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [
            RetrievedVideoChunk(
                chunk=self.chunks[idx],
                score=round(score, 4),
                tfidf_score=round(float(tfidf_scores[idx]), 4),
                bm25_score=round(float(bm25_norm[idx]), 4),
            )
            for idx, score in scored[: max(1, min(top_k, len(scored)))]
        ]
