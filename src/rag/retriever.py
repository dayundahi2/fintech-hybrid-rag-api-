"""하이브리드 검색기: BM25 + 벡터(TF-IDF) + RRF + 리랭킹.

외부 임베딩 모델 없이 100% 로컬에서 재현 가능하도록,
- BM25: 한국어 어간 + 문자 바이그램 토큰
- 벡터 검색: 어간 + 문자 2·3그램 + 단어 바이그램의 TF-IDF 코사인 유사도
- 결합: Reciprocal Rank Fusion (k=60)
- 리랭킹: 조항/핵심수치/구문 매칭 가중합 (reranker.py)
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from .chunker import Chunk
from .reranker import Reranker
from .tokenizer import lexical_tokens, vector_tokens

VALID_MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


@dataclass
class RetrievalHit:
    chunk: Chunk
    rank: int
    score: float
    bm25_score: float | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    dense_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    rerank_features: dict | None = field(default=None)

    def to_dict(self, include_text: bool = True) -> dict:
        d = {
            "rank": self.rank,
            "score": round(float(self.score), 6),
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "doc_title": self.chunk.doc_title,
            "article_no": self.chunk.article_no,
            "section": self.chunk.section,
            "citation_label": self.chunk.citation_label,
            "part": self.chunk.part,
            "parts": self.chunk.parts,
            "bm25_score": None if self.bm25_score is None else round(float(self.bm25_score), 4),
            "bm25_rank": self.bm25_rank,
            "dense_score": None if self.dense_score is None else round(float(self.dense_score), 4),
            "dense_rank": self.dense_rank,
            "rrf_score": None if self.rrf_score is None else round(float(self.rrf_score), 6),
            "rerank_score": None if self.rerank_score is None else round(float(self.rerank_score), 4),
            "rerank_features": self.rerank_features,
        }
        if include_text:
            d["text"] = self.chunk.text
        return d


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 60,
        w_bm25: float = 1.0,
        w_dense: float = 1.0,
        rerank_pool: int = 12,
        weights: dict | None = None,
    ):
        if not chunks:
            raise ValueError("검색 인덱스를 만들 청크가 없습니다.")
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k
        self.w_bm25 = w_bm25
        self.w_dense = w_dense
        self.rerank_pool = min(rerank_pool, len(chunks))
        self.reranker = Reranker(weights)
        self._build_bm25()
        self._build_vector()

    # ---------------- BM25 ----------------
    def _build_bm25(self) -> None:
        self._bm25_tokens = [lexical_tokens(c.search_text) for c in self.chunks]
        self._bm25_tf = [Counter(toks) for toks in self._bm25_tokens]
        self._bm25_len = [len(toks) for toks in self._bm25_tokens]
        self._avgdl = sum(self._bm25_len) / len(self._bm25_len) if self._bm25_len else 0.0
        df: Counter = Counter()
        for tf in self._bm25_tf:
            df.update(tf.keys())
        n = len(self.chunks)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self._bm25_vocab_size = len(self._idf)

    def _bm25_scores(self, query: str) -> np.ndarray:
        q_tokens = lexical_tokens(query)
        scores = np.zeros(len(self.chunks), dtype=np.float64)
        if not q_tokens or self._avgdl == 0:
            return scores
        q_tf = Counter(q_tokens)
        for term, qtf in q_tf.items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i, tf_map in enumerate(self._bm25_tf):
                tf = tf_map.get(term, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * self._bm25_len[i] / self._avgdl)
                scores[i] += idf * (tf * (self.k1 + 1) / denom) * min(qtf, 3) ** 0.5
        return scores

    # ---------------- Vector (TF-IDF cosine) ----------------
    def _build_vector(self) -> None:
        tokenized = [vector_tokens(c.search_text) for c in self.chunks]
        df: Counter = Counter()
        for toks in tokenized:
            df.update(set(toks))
        n = len(self.chunks)
        self._vec_idf = {t: math.log((1 + n) / (1 + d)) + 1.0 for t, d in df.items()}
        self._vec_vocab = {t: i for i, t in enumerate(sorted(self._vec_idf))}
        mat = np.zeros((n, len(self._vec_vocab)), dtype=np.float32)
        for row, toks in enumerate(tokenized):
            tf = Counter(toks)
            for t, c in tf.items():
                j = self._vec_vocab[t]
                mat[row, j] = (1.0 + math.log(c)) * self._vec_idf[t]
            norm = float(np.linalg.norm(mat[row]))
            if norm > 0:
                mat[row] /= norm
        self._vec_matrix = mat
        self._vec_vocab_size = len(self._vec_vocab)

    def _dense_scores(self, query: str) -> np.ndarray:
        q_tokens = vector_tokens(query)
        qvec = np.zeros(len(self._vec_vocab), dtype=np.float32)
        if not q_tokens:
            return np.zeros(len(self.chunks), dtype=np.float32)
        tf = Counter(q_tokens)
        for t, c in tf.items():
            j = self._vec_vocab.get(t)
            if j is None:
                continue
            qvec[j] = (1.0 + math.log(c)) * self._vec_idf[t]
        norm = float(np.linalg.norm(qvec))
        if norm > 0:
            qvec /= norm
        return self._vec_matrix @ qvec

    # ---------------- Rankings & fusion ----------------
    @staticmethod
    def _rank_map(scores: np.ndarray) -> tuple[dict[int, float], dict[int, int]]:
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
        score_map = {i: float(scores[i]) for i in range(len(scores))}
        rank_map = {idx: rank for rank, idx in enumerate(order, start=1)}
        return score_map, rank_map

    def _rrf(self, bm25_ranks: dict[int, int], dense_ranks: dict[int, int]) -> dict[int, float]:
        rrf: dict[int, float] = defaultdict(float)
        for idx, rank in bm25_ranks.items():
            rrf[idx] += self.w_bm25 / (self.rrf_k + rank)
        for idx, rank in dense_ranks.items():
            rrf[idx] += self.w_dense / (self.rrf_k + rank)
        return dict(rrf)

    def _make_hit(self, idx: int, rank: int, score: float, bm25_s, bm25_r, dense_s, dense_r,
                  rrf_map: dict[int, float] | None = None,
                  rerank_score: float | None = None, rerank_features: dict | None = None) -> RetrievalHit:
        return RetrievalHit(
            chunk=self.chunks[idx],
            rank=rank,
            score=score,
            bm25_score=bm25_s.get(idx),
            bm25_rank=bm25_r.get(idx),
            dense_score=dense_s.get(idx),
            dense_rank=dense_r.get(idx),
            rrf_score=None if rrf_map is None else rrf_map.get(idx),
            rerank_score=rerank_score,
            rerank_features=rerank_features,
        )

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid_rerank") -> list[RetrievalHit]:
        if mode not in VALID_MODES:
            raise ValueError(f"지원하지 않는 검색 모드입니다: {mode} (가능: {', '.join(VALID_MODES)})")
        top_k = max(1, min(int(top_k), len(self.chunks)))

        bm25_scores = self._bm25_scores(query)
        bm25_score_map, bm25_rank_map = self._rank_map(bm25_scores)

        if mode == "bm25":
            order = sorted(range(len(self.chunks)), key=lambda i: (-float(bm25_scores[i]), i))[:top_k]
            return [
                self._make_hit(i, r, float(bm25_scores[i]), bm25_score_map, bm25_rank_map, {}, {})
                for r, i in enumerate(order, start=1)
            ]

        dense_scores = self._dense_scores(query)
        dense_score_map, dense_rank_map = self._rank_map(dense_scores)

        if mode == "dense":
            order = sorted(range(len(self.chunks)), key=lambda i: (-float(dense_scores[i]), i))[:top_k]
            return [
                self._make_hit(i, r, float(dense_scores[i]), bm25_score_map, bm25_rank_map,
                               dense_score_map, dense_rank_map)
                for r, i in enumerate(order, start=1)
            ]

        rrf_map = self._rrf(bm25_rank_map, dense_rank_map)
        rrf_order = sorted(range(len(self.chunks)), key=lambda i: (-rrf_map.get(i, 0.0), i))

        if mode == "hybrid":
            return [
                self._make_hit(i, r, rrf_map.get(i, 0.0), bm25_score_map, bm25_rank_map,
                               dense_score_map, dense_rank_map, rrf_map)
                for r, i in enumerate(rrf_order[:top_k], start=1)
            ]

        # hybrid_rerank
        pool = rrf_order[: self.rerank_pool]
        max_rrf = max((rrf_map.get(i, 0.0) for i in pool), default=0.0)
        reranked = []
        for i in pool:
            out = self.reranker.score(query, self.chunks[i], rrf_map.get(i, 0.0), max_rrf)
            reranked.append((i, out.score, out.features))
        reranked.sort(key=lambda x: (-x[1], rrf_map.get(x[0], 0.0), x[0]))
        hits: list[RetrievalHit] = []
        for r, (i, score, feats) in enumerate(reranked[:top_k], start=1):
            hits.append(
                self._make_hit(
                    i, r, score, bm25_score_map, bm25_rank_map, dense_score_map, dense_rank_map,
                    rrf_map, rerank_score=score, rerank_features=feats,
                )
            )
        return hits

    @property
    def stats(self) -> dict:
        return {
            "chunk_count": len(self.chunks),
            "bm25_vocab_size": self._bm25_vocab_size,
            "vector_vocab_size": self._vec_vocab_size,
            "avg_chunk_tokens": round(self._avgdl, 2),
            "rrf_k": self.rrf_k,
            "rrf_weights": {"bm25": self.w_bm25, "dense": self.w_dense},
            "rerank_pool": self.rerank_pool,
            "rerank_weights": self.reranker.weights,
        }
