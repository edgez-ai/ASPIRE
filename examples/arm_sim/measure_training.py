"""Run one arm training condition and count outbound API requests without storing credentials."""
import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

from sol_live_learning import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--memory", type=Path)
    args = parser.parse_args()
    counts = {"responses": 0, "embeddings": 0}
    def count(event, values):
        if event == "urllib.Request":
            url = urlsplit(values[0])
            route = url.path.rsplit("/", 1)[-1]
            if url.hostname == "api.openai.com" and route in counts:
                counts[route] += 1
    sys.addaudithook(count)
    if args.out.exists():
        parser.error("Choose a new output directory")
    try:
        ok = train(args.out, args.memory)
    finally:
        if args.out.is_dir():
            (args.out/"requests.json").write_text(json.dumps(counts))
    raise SystemExit(0 if ok else 1)
