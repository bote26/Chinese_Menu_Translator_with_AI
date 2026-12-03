"""Typed data structures for the menu-scanning pipeline.

The flow is: image -> one multimodal call -> EnrichedItem[] -> MenuResult.

Every model is a pydantic model so the FastAPI layer (added later) can return
`MenuResult.model_dump()` straight from the endpoint.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

# 0 = not spicy, 1 = mild, 2 = medium, 3 = very spicy.
SpiceLevel = Literal[0, 1, 2, 3]


class DishInfo(BaseModel):
    """Everything the LLM is asked to produce for one dish."""

    is_dish: bool = True
    pinyin: str = ""
    en: str = ""
    description: str = ""
    ingredients: list[str] = Field(default_factory=list)
    category: str = ""
    spice_level: SpiceLevel = 0
    vegetarian: bool | None = None
    allergens: list[str] = Field(default_factory=list)
    price_comment: str = ""
    confidence: float = 1.0
    # Filled when is_dish is False: why this line was discarded.
    reason: str = ""


class EnrichedItem(BaseModel):
    """A menu item: the model's transcription of the line, plus its reading."""

    id: int
    cn: str
    price_raw: str | None = None
    price_value: float | None = None
    currency: str = "CNY"
    price_display: str = ""
    section: str | None = None
    # English printed on the board for this dish (empty on Chinese-only menus).
    en_printed: str = ""
    dish: DishInfo = Field(default_factory=DishInfo)


class MenuResult(BaseModel):
    """Full result of scanning one image. This is the API response body."""
    source: str = ""
    image_size: tuple[int, int] = (0, 0)
    llm_model: str = ""
    items: list[EnrichedItem] = Field(default_factory=list)
    sections: list[str] = Field(default_factory=list)
    # The exact Chinese vector the model transcribed (only filled on request).
    vector: list[dict[str, Any]] = Field(default_factory=list)
    # Lines the model rejected (app buttons, watermarks, store names...).
    dropped: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


def has_dish_facts(item: EnrichedItem) -> bool:
    """True when the model actually described this dish.

    Content-based on purpose. `confidence` cannot carry this: the extractor keeps
    the model's own score even when `explain=False` returned no fields, and
    `spice_level == 0` is the default, not a claim that the dish is mild.

    Everything downstream keys off this. A dish without facts must never be
    described as vegetarian, mild, or free of an allergen - nobody looked.
    """
    dish = item.dish
    return bool((dish.category or "").strip() or (dish.en or "").strip()) and (
        dish.confidence > 0
    )

