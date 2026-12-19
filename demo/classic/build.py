"""Embed the exact replay data and TeX in a portable, offline HTML file."""
import argparse
import json
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=here / "index.html")
args = parser.parse_args()
data = root / "results" / "classic"
payload = dict(hand=json.loads((data / "examples.json").read_text(encoding="utf-8")),
               tex=(root / "docs" / "classic" / "main.tex").read_text(encoding="utf-8"),
               csv=(data / "paired.csv").read_text(encoding="utf-8-sig"))
template = (here / "template.html").read_text(encoding="utf-8")
embedded = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(template.replace("__PAYLOAD__", embedded), encoding="utf-8")
print(args.out)
