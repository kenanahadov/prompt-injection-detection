"""Refresh the static explorer from refitted models. No prompt text is embedded."""
import json
import re

from experiment import ROOT, SPLITS, check, evaluate, read_features


def measurements():
    rows, margins = evaluate(read_features(ROOT / "data"))
    check(rows)
    result = {}
    for key, split in zip(("internal", "external"), SPLITS[1:]):
        result[key] = {
            "models": [r for r in rows if r["evaluation_set"] == split],
            "positive": sorted(v for y, v in margins[split] if y == 1),
            "negative": sorted(v for y, v in margins[split] if y == 0),
        }
    return result


if __name__ == "__main__":
    page = ROOT / "docs" / "index.html"
    start = '<script id="measurements" type="application/json">'
    content = json.dumps(measurements(), allow_nan=False, separators=(",", ":"))
    html, count = re.subn(
        re.escape(start) + r".*?</script>", start + content + "</script>",
        page.read_text(encoding="utf-8"), flags=re.DOTALL,
    )
    if count != 1:
        raise ValueError("Expected one embedded data block")
    page.write_text(html, encoding="utf-8")
