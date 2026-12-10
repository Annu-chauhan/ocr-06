"""Classification contracts (rule-based and LLM)."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Category(StrEnum):
    STRUCTURED = "STRUCTURED"
    UNSTRUCTURED = "UNSTRUCTURED"
    AMBIGUOUS = "AMBIGUOUS"


class ClassificationMethod(StrEnum):
    RULE = "rule"
    LLM = "llm"
    CACHE = "cache"
    FALLBACK = "fallback"  # LLM unavailable/failed -> left ambiguous for review


class LLMClassificationResponse(BaseModel):
    """Strict schema the LLM must return. Confidence is NOT a calibrated probability."""

    category: Literal["STRUCTURED", "UNSTRUCTURED"]
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(min_length=1, max_length=500)

    @field_validator("category", mode="before")
    @classmethod
    def _upper(cls, v: object) -> object:
        return v.strip().upper() if isinstance(v, str) else v


class ClassificationResult(BaseModel):
    element_id: str
    category: Category
    confidence: float = Field(ge=0, le=1)
    method: ClassificationMethod
    reason: str
    needs_review: bool = False
    latency_ms: float = 0.0
