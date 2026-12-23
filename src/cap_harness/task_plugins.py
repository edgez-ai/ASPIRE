"""Discover task plugins and launch their existing CLIs in separate processes."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def discover(roots):
    plugins = {}
    seen = set()
    for root in roots:
        for manifest in sorted(Path(root).glob("*/aspire-plugin.json")):
            manifest = manifest.resolve()
            if manifest in seen:
                continue
            seen.add(manifest)
            data = json.loads(manifest.read_text(encoding="utf-8-sig"))
            name = data["id"]
            if data.get("api_version") != 1 or not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", name):
                raise ValueError(f"Invalid plugin ID or API version in {manifest}")
            entry = (manifest.parent / data["entry"]).resolve()
            if not entry.is_relative_to(manifest.parent) or entry.suffix != ".py" or not entry.is_file():
                raise ValueError(f"Invalid plugin entry in {manifest}")
            if name in plugins:
                raise ValueError(f"Duplicate plugin ID {name}: {plugins[name]} and {entry}")
            plugins[name] = entry
    return plugins


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin-dir", action="append", type=Path, default=[])
    parser.add_argument("--memory-dir", type=Path, default=os.getenv("ASPIRE_MEMORY_DIR","outputs/chroma"))
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("list")
    run = modes.add_parser("run")
    run.add_argument("plugin")
    run.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    roots = [Path(__file__).resolve().parents[2]/"plugins", Path(sys.prefix)/"share/aspire/plugins",
             *filter(None, os.getenv("ASPIRE_PLUGIN_PATH","").split(os.pathsep)), *args.plugin_dir]
    try:
        plugins = discover(roots)
    except (OSError, KeyError, TypeError, ValueError) as err:
        parser.error(str(err))
    if args.action == "list":
        for name in sorted(plugins):
            print(name)
        return 0
    if args.plugin not in plugins:
        parser.error(f"Unknown plugin: {args.plugin}")
    env = dict(os.environ, ASPIRE_PLUGIN_ID=args.plugin, ASPIRE_MEMORY_DIR=str(args.memory_dir.resolve()))
    # Make the same harness available to checkout and installed plugins.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parents[1]),
                                                      env.get("PYTHONPATH"))))
    return subprocess.run([sys.executable, str(plugins[args.plugin]), *args.args], env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
