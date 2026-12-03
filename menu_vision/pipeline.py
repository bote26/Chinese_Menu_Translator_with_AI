"""Pipeline orchestration: image bytes in, structured translated menu out.

This module is the intended seam for the HTTP layer. A FastAPI handler should
be no more than:

    result = scan_menu(await file.read())
    return result.model_dump()

One reader sits behind that call: a single multimodal request that transcribes
the board and explains every dish. `scan_menu` is synchronous and CPU/IO bound.
Under a real server run it in a threadpool (`run_in_threadpool`) or a worker so
it does not block the event loop.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from .config import Settings
from .llm import LLMError, VisionClient, vision_client
from .models import MenuResult
from .pricing import annotate_prices
from .vision import (
    build_vision_messages,
    build_vision_prompt,
    encode_image,
    parse_vision_rows,
)


def scan_menu(
    image: bytes | str | Path,
    *,
    settings: Settings | None = None,
    client: VisionClient | None = None,
    enrich: bool = True,
    include_vector: bool = False,
    progress: Callable[[str], None] | None = None,
) -> MenuResult:
    """Scan one menu image end to end.

    Args:
        image: raw bytes from an upload, or a path on disk.
        settings: injected config; defaults to environment variables.
        client: injected model client exposing `chat_json_messages` and
            `model`. Defaults to the configured vision endpoint.
        enrich: False asks only for names and prices, which is roughly 3x
            faster than a full explanation.
        include_vector: also return the Chinese `{id, cn, price}` records the
            model transcribed.
        progress: optional `callback(message)` invoked at each stage boundary.
            A vision call takes tens of seconds, so a UI can report what is
            happening instead of showing one frozen spinner.

    Returns:
        MenuResult, ready to serialize as the API response. A missing API key
        is reported as a warning on an empty result rather than raised: the
        model *is* the reader, so there is nothing to fall back to, and a
        caller that gets an exception cannot show the user why.
    """
    settings = settings or Settings.from_env()

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    if client is None and not settings.llm_api_key:
        return MenuResult(
            source="<bytes>" if isinstance(image, (bytes, bytearray)) else str(image),
            warnings=[
                "No MENU_LLM_API_KEY is configured. The vision model is the only "
                "reader, so the photo cannot be scanned without one."
            ],
            metrics={"total_ms": 0.0},
        )

    return _scan_vision(
        image,
        settings=settings,
        client=client,
        explain=enrich,
        include_vector=include_vector,
        progress=report,
    )


# --------------------------------------------------------------------------- #
# Vision extractor
# --------------------------------------------------------------------------- #
def _scan_vision(
    image: bytes | str | Path,
    *,
    settings: Settings,
    client: Any,
    explain: bool,
    include_vector: bool,
    progress: Callable[[str], None],
) -> MenuResult:
    client = client or vision_client(settings)
    model = getattr(client, "model", "") or settings.vision_model
    source = "<bytes>" if isinstance(image, (bytes, bytearray)) else str(image)

    progress("Preparing the photo")
    started = perf_counter()
    payload, image_size = encode_image(image, settings)
    encode_ms = (perf_counter() - started) * 1000

    result = MenuResult(
        source=source,
        image_size=image_size,
        llm_model=model,
        metrics={
            "explain": explain,
            "encode_ms": round(encode_ms, 1),
            "image_kb": round(len(payload) * 3 / 4 / 1024, 1),
        },
    )

    progress(
        f"Reading the menu with {model}" if explain else f"Transcribing with {model}"
    )
    started = perf_counter()
    try:
        rows = client.chat_json_messages(
            build_vision_messages(payload, build_vision_prompt(settings, explain=explain))
        )
    except LLMError as exc:
        # There is nothing to fall back on: the model *is* the reader. Say so
        # plainly instead of returning an empty menu that looks like a bad photo.
        result.warnings.append(f"Vision extraction failed: {exc}")
        result.metrics["total_ms"] = round(encode_ms + (perf_counter() - started) * 1000, 1)
        return result
    model_ms = (perf_counter() - started) * 1000

    usage = getattr(client, "last_usage", None) or {}
    if usage.get("total_tokens"):
        result.metrics["tokens"] = {
            key: int(usage.get(key) or 0)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens")
        }

    items, dropped, sections, warnings = parse_vision_rows(
        rows, currency=settings.currency, explain=explain
    )
    result.items = items
    result.dropped = dropped
    result.sections = sections
    result.warnings.extend(warnings)
    if not items:
        result.warnings.append(
            "The model found no dishes in this photo. Check that the menu is in "
            "frame and legible."
        )
    if include_vector:
        result.vector = [
            {
                "id": item.id,
                "cn": item.cn,
                "price": item.price_raw,
                "price_value": item.price_value,
                "section": item.section,
            }
            for item in items
        ]

    # Price comparisons are arithmetic: computed here from the parsed numbers so
    # the sentence can never contradict `price_value`, and the same price always
    # gets the same description. Category grouping is available only when the
    # model explained the dishes, and it degrades to a flat comparison when it
    # did not.
    annotate_prices(result.items)

    result.metrics["vision_ms"] = round(model_ms, 1)
    result.metrics["items_returned"] = len(result.items)
    result.metrics["items_dropped"] = len(result.dropped)
    result.metrics["total_ms"] = round(encode_ms + model_ms, 1)
    return result
