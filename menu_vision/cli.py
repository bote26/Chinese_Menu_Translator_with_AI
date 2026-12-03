"""Command-line harness: same pipeline the API will call, no server needed.

    python -m menu_vision.cli test.jpg test2.jpg test3.jpg --json out/
    python -m menu_vision.cli test.jpg --no-llm
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .models import MenuResult
from .pipeline import scan_menu


def _print_table(result: MenuResult) -> None:
    print(f"\n=== {result.source}  {result.image_size[0]}x{result.image_size[1]}  "
          f"vision={result.llm_model or '-'}")
    print(f"    {result.metrics}")
    if not result.items:
        print("    (no items)")
    for item in result.items:
        dish = item.dish
        price = item.price_display or "(no price)"
        line = f"  {item.id:>2}. {item.cn}  {price}"
        if dish.en:
            line += f"  ->  {dish.en}"
        print(line)
        if dish.pinyin:
            print(f"      pinyin: {dish.pinyin}   spice: {dish.spice_level}/3"
                  f"   veg: {dish.vegetarian}   cat: {dish.category}")
        if dish.description:
            print(f"      {dish.description}")
        if dish.price_comment:
            print(f"      price: {dish.price_comment}")
    if result.dropped:
        print("  -- dropped as non-menu text:")
        for dropped in result.dropped:
            print(f"     {dropped['cn']}  ({dropped['reason']})")
    for warning in result.warnings:
        print(f"  ! {warning}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scan Chinese menu images.")
    parser.add_argument("images", nargs="+", help="image paths")
    parser.add_argument("--json", metavar="DIR", help="write one JSON file per image into DIR")
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="transcribe names and prices only (fast); no explanations",
    )
    parser.add_argument(
        "--vector", action="store_true",
        help="print the Chinese {id, cn, price} records the model transcribed",
    )
    args = parser.parse_args(argv)

    for name in args.images:
        path = Path(name)
        if not path.exists():
            print(f"missing: {path}", file=sys.stderr)
            continue
        try:
            result = scan_menu(
                path,
                enrich=not args.no_llm,
                include_vector=args.vector,
            )
        except Exception as exc:  # one bad photo should not kill the batch
            print(f"{path}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        _print_table(result)
        if args.vector:
            print("  vector transcribed by the model:")
            print("  " + json.dumps(result.vector, ensure_ascii=False)[:1200])
        if args.json:
            out_dir = Path(args.json)
            out_dir.mkdir(parents=True, exist_ok=True)
            target = out_dir / f"{path.stem}.json"
            target.write_text(
                json.dumps(result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"  json -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
