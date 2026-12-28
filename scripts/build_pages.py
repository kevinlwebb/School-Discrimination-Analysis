#!/usr/bin/env python3
"""Build static GitHub Pages bundle for Georgia School Discrimination Analysis.

Uses only the Python standard library so GitHub Actions can build docs/
without heavy ML dependencies.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    docs_dir = root / "docs"
    data_dir = docs_dir / "data"
    figures_dir = docs_dir / "assets" / "figures"
    interactive_dir = docs_dir / "assets" / "interactive"

    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    interactive_dir.mkdir(parents=True, exist_ok=True)

    summary_src = root / "reports" / "analysis_summary.json"
    summary = json.loads(summary_src.read_text(encoding="utf-8"))
    summary["built_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    (data_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    src_figures = root / "reports" / "figures"
    copied_figs = 0
    if src_figures.exists():
        for png in sorted(src_figures.glob("*.png")):
            shutil.copy2(png, figures_dir / png.name)
            copied_figs += 1

    src_map = root / "reports" / "interactive" / "georgia_schools_allegations_map.html"
    if src_map.exists():
        shutil.copy2(src_map, interactive_dir / src_map.name)

    print(f"Built docs/ ({copied_figs} figures, map copied={src_map.exists()})")


if __name__ == "__main__":
    main()
