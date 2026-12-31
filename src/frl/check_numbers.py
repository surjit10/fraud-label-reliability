"""Step 9: every number in the README and the report must come from results/.

A number in the docs passes if some value in results/ (CSV cells, key_numbers.json, best_model.json)
rounds to it at the precision shown, as is or x100 for percentages. Design settings (the 1% budget,
15/30/60 days, 5 seeds, ...) and small counts are not results, so they are skipped."""
import json
import re
import sys

import numpy as np
import pandas as pd

from frl.config import RESULTS, ROOT

DOCS = [ROOT / "README.md", ROOT / "reports" / "risk_report.md"]
NUMBER = re.compile(r"(?<![\w.|/-])([−+-]?)(\$?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(%?)(?![\w|/])")
SETTINGS = {1, 2, 5, 15, 20, 30, 60, 95}            # %-values and days that are design choices, not results


def known_values():
    vals = [json.loads((RESULTS / "key_numbers.json").read_text()), json.loads((RESULTS / "best_model.json").read_text())["params"]]
    flat = [v for d in vals for v in d.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    for f in RESULTS.glob("*.csv"):
        flat += pd.read_csv(f).select_dtypes("number").to_numpy().ravel().tolist()
    v = np.abs(np.array(flat, float))
    return v[np.isfinite(v)]


def prose(text):
    """Drop code blocks, inline code and link targets: they hold paths and commands, not results."""
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"`[^`]*`", "", text)
    return re.sub(r"\]\([^)]*\)", "]", text)


def check(path, known):
    bad = []
    for line_no, line in enumerate(prose(path.read_text()).splitlines(), 1):
        for m in NUMBER.finditer(line):
            sign, dollar, whole, dec, pct = m.groups()
            value = abs(float(whole.replace(",", "") + (dec or "")))
            places = len(dec) - 1 if dec else 0
            if not dollar and not dec and (value <= 1000 if not pct else value in SETTINGS):
                continue                              # counts, periods, settings
            scaled = [known, known * 100] if pct else [known]
            if not any(np.any(np.isclose(np.round(k, places), value, atol=10 ** -places / 2)) for k in scaled):
                bad.append(f"{path.name}:{line_no}: {m.group(0).strip()}   …{line.strip()[max(0, m.start() - 40):m.end() + 20]}…")
    return bad


def main():
    known = known_values()
    bad = [b for doc in DOCS for b in check(doc, known)]
    print(f"checked {len(DOCS)} documents against {len(known):,} values in results/")
    print("\n".join(bad) if bad else "all numbers match results/")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
