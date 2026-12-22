"""Make a private offline report. Never place its output under web/."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "local-notes/tree-20261221"


def render(studies):
    # HTML parser treats a closing script tag inside JSON as markup.
    data = json.dumps(studies, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    metrics = (ROOT / "web/trace-metrics.js").read_text()
    styles = (ROOT / "scripts/image_review.css").read_text()
    review = (ROOT / "scripts/image_review.js").read_text()
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RUSH · Training images</title><style>{styles}</style></head>
<body><main><header><small>RUSH &nbsp; / &nbsp; PRIVATE REVIEW</small>
<h1>Training images</h1><p>Explore the examples behind each rule. Golden labels and training weights stay fixed.</p></header>
<div id="controls"></div>
<details><summary>How to read the scores</summary><div id="explain"></div></details>
<section id="stats" aria-live="polite"></section><section id="grid"></section>
<button id="more" type="button" hidden>Show more images</button>
<script id="records" type="application/json">{data}</script>
<script>{metrics}</script><script>{review}</script></main></body></html>"""


def main():
    if TRACES.resolve() != TRACES:
        raise ValueError("Local review directory must not be redirected")
    reports = []
    for name, demo, run, n in (("kg", "genai", 21, 200), ("tree", "genai", "tree", 80), ("kg", "mnist", 15, 200)):
        r = json.loads((TRACES / f"{name}-images-{demo}.json").read_text())
        if (r["schema"], r["demo"], r["run"], len(r["images"])) != (1, demo, run, n):
            raise ValueError("Wrong training study")
        reports.append(r)
    with NamedTemporaryFile("w", encoding="utf-8", dir=TRACES, delete=False) as out:
        out.write(render(reports))
    Path(out.name).replace(TRACES / "training-images.html")


if __name__ == "__main__":
    main()
