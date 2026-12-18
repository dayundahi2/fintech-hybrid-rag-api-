"""수치 표현 추출·정규화 유틸리티.

질문과 근거 조항에 등장하는 수치(%, 원, 개월, 회 등)를 같은 단위로 비교하기 위해 쓴다.
예: "5,000만원" -> ("krw", 50000000.0), "36개월" -> ("months", 36.0), "3.5%" -> ("percent", 3.5)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_QUANTITY_RE = re.compile(
    r"(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>%|퍼센트|억\s*원|만\s*원|천\s*원|원|개월|년|일|회|개|장|건|포인트|자리)"
)

_UNIT_MAP = {
    "%": ("percent", 1.0),
    "퍼센트": ("percent", 1.0),
    "원": ("krw", 1.0),
    "천원": ("krw", 1_000.0),
    "만원": ("krw", 10_000.0),
    "억원": ("krw", 100_000_000.0),
    "개월": ("months", 1.0),
    "년": ("months", 12.0),
    "일": ("days", 1.0),
    "회": ("count", 1.0),
    "개": ("count", 1.0),
    "장": ("count", 1.0),
    "건": ("count", 1.0),
    "자리": ("count", 1.0),
    "포인트": ("point", 1.0),
}


@dataclass(frozen=True)
class Quantity:
    kind: str
    value: float
    raw: str

    @property
    def key(self) -> tuple[str, float]:
        return (self.kind, round(self.value, 4))


def extract_quantities(text: str) -> list[Quantity]:
    out: list[Quantity] = []
    if not text:
        return out
    for m in _QUANTITY_RE.finditer(text):
        num = float(m.group("num").replace(",", ""))
        unit = re.sub(r"\s+", "", m.group("unit"))
        kind, mult = _UNIT_MAP[unit]
        out.append(Quantity(kind=kind, value=num * mult, raw=m.group(0).strip()))
    return out


def quantity_keys(text: str) -> set[tuple[str, float]]:
    return {q.key for q in extract_quantities(text)}


def matches_any_quantity(q: Quantity, keys: set[tuple[str, float]]) -> bool:
    return q.key in keys
