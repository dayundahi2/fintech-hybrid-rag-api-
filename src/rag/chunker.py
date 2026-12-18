"""조항 경계 기반 청커.

`data/corpus/*.md`의 각 문서는 YAML 프런트매터와 `## 제N조 (제목)` 헤딩으로
이루어진다. 청커는 조항 단위로 청크를 만들고, 조항이 max_chars보다 길면
문단/문장 경계에서 part로 나눈다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

ARTICLE_HEADING_RE = re.compile(r"^##\s+(제\s*\d+\s*조)\s*(?:\(([^)]*)\))?\s*$", re.MULTILINE)
FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。])\s+|\n+")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    article_no: str
    section: str
    category: str
    effective_date: str
    publisher: str
    text: str
    part: int = 1
    parts: int = 1
    source_file: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def search_text(self) -> str:
        """검색 인덱스에 넣는 텍스트(섹션 제목 + 본문). 문서 제목은 공통이라 제외한다."""
        return f"{self.section} {self.text}".strip()

    @property
    def citation_label(self) -> str:
        return f"{self.doc_title} {self.article_no}"

    @property
    def heading(self) -> str:
        return f"{self.article_no} ({self.section})" if self.section else self.article_no

    @property
    def char_count(self) -> int:
        return len(self.text)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "article_no": self.article_no,
            "section": self.section,
            "category": self.category,
            "effective_date": self.effective_date,
            "publisher": self.publisher,
            "text": self.text,
            "part": self.part,
            "parts": self.parts,
            "citation_label": self.citation_label,
            "char_count": self.char_count,
        }


def parse_front_matter(raw: str) -> tuple[dict, str]:
    m = FRONT_MATTER_RE.match(raw)
    if not m:
        return {}, raw
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, raw[m.end() :]


def _split_long_text(text: str, max_chars: int) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    # 1) 빈 줄(문단) 경계로 먼저 묶는다.
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            units.append(para)
        else:
            # 2) 긴 문단은 문장/목록 항목 단위로 나눈다.
            for sent in SENTENCE_SPLIT_RE.split(para):
                sent = sent.strip()
                if sent:
                    units.append(sent)
    parts: list[str] = []
    buf = ""
    for unit in units:
        if len(unit) > max_chars:
            if buf:
                parts.append(buf.strip())
                buf = ""
            for i in range(0, len(unit), max_chars):
                parts.append(unit[i : i + max_chars].strip())
            continue
        candidate = f"{buf}\n{unit}".strip() if buf else unit
        if len(candidate) <= max_chars:
            buf = candidate
        else:
            if buf:
                parts.append(buf.strip())
            buf = unit
    if buf:
        parts.append(buf.strip())
    return [p for p in parts if p]


def parse_markdown(raw: str, source_file: str = "", max_chars: int = 900) -> list[Chunk]:
    meta, body = parse_front_matter(raw)
    doc_id = meta.get("doc_id") or Path(source_file).stem
    doc_title = meta.get("doc_title") or doc_id
    category = meta.get("category", "")
    effective_date = meta.get("effective_date", "")
    publisher = meta.get("publisher", "")

    lines = body.splitlines()
    # 첫 번째 '# 제목'은 문서 제목이므로 본문에서 제외한다.
    cleaned: list[str] = []
    for line in lines:
        if not cleaned and line.startswith("# "):
            continue
        cleaned.append(line)
    body = "\n".join(cleaned)

    # 헤딩 위치를 찾아 조항별로 자른다.
    matches = list(ARTICLE_HEADING_RE.finditer(body))
    sections: list[tuple[str, str, str]] = []  # (article_no, section, text)
    if not matches:
        if body.strip():
            sections.append(("전문", "머리말", body.strip()))
    else:
        preamble = body[: matches[0].start()].strip()
        if preamble:
            sections.append(("전문", "머리말", preamble))
        for i, m in enumerate(matches):
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
            article_no = re.sub(r"\s+", "", m.group(1))
            section = (m.group(2) or "").strip()
            text = body[start:end].strip()
            if text:
                sections.append((article_no, section, text))

    chunks: list[Chunk] = []
    for article_no, section, text in sections:
        parts = _split_long_text(text, max_chars)
        m_art = re.fullmatch(r"제(\d+)조", article_no)
        slug = f"art{int(m_art.group(1)):02d}" if m_art else "preamble"
        for idx, part_text in enumerate(parts, start=1):
            chunk_id = f"{doc_id}__{slug}"
            if len(parts) > 1:
                chunk_id += f"__p{idx}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    doc_title=doc_title,
                    article_no=article_no,
                    section=section,
                    category=category,
                    effective_date=effective_date,
                    publisher=publisher,
                    text=part_text,
                    part=idx,
                    parts=len(parts),
                    source_file=Path(source_file).name,
                )
            )
    return chunks


def load_corpus(corpus_dir: str | Path, max_chars: int = 900) -> list[Chunk]:
    corpus_path = Path(corpus_dir)
    if not corpus_path.exists():
        raise FileNotFoundError(f"코퍼스 디렉터리를 찾을 수 없습니다: {corpus_path}")
    chunks: list[Chunk] = []
    for md_file in sorted(corpus_path.glob("*.md")):
        raw = md_file.read_text(encoding="utf-8")
        chunks.extend(parse_markdown(raw, source_file=str(md_file), max_chars=max_chars))
    if not chunks:
        raise ValueError(f"코퍼스가 비어 있습니다: {corpus_path}")
    return chunks


def corpus_stats(chunks: list[Chunk]) -> dict:
    docs: dict[str, dict] = {}
    for c in chunks:
        d = docs.setdefault(
            c.doc_id,
            {
                "doc_id": c.doc_id,
                "doc_title": c.doc_title,
                "category": c.category,
                "effective_date": c.effective_date,
                "articles": set(),
                "chunks": 0,
                "chars": 0,
            },
        )
        d["articles"].add(c.article_no)
        d["chunks"] += 1
        d["chars"] += c.char_count
    doc_list = []
    for d in sorted(docs.values(), key=lambda x: x["doc_id"]):
        d["article_count"] = len([a for a in d["articles"] if a.startswith("제")])
        d["articles"] = sorted(d["articles"])
        doc_list.append(d)
    return {
        "document_count": len(docs),
        "chunk_count": len(chunks),
        "total_chars": sum(c.char_count for c in chunks),
        "avg_chunk_chars": round(sum(c.char_count for c in chunks) / len(chunks), 1),
        "max_chunk_chars": max(c.char_count for c in chunks),
        "article_count": sum(1 for c in chunks if c.article_no.startswith("제")),
        "documents": doc_list,
    }
