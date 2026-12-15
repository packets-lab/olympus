"""List or check the local files a benchmark needs, without loading weights."""

import argparse
import hashlib
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / 'olympus' / 'configs' / 'benchmarks' / 'config.yaml'


def required_files(entry):
    kind = entry.get("kind", "model")
    if kind == "astraea":
        base = Path((entry.get("astraea") or {}).get("model", "astraea/models/py"))
        return [base / name for name in (
            "checkpoint", "model-299.index", "model-299.meta",
            "model-299.data-00000-of-00001")]
    if kind != "model":
        return []
    checkpoint = Path(entry["checkpoint"])
    paths = [checkpoint, checkpoint.parent.parent / "telemetry/config.resolved.yaml"]
    if entry.get("config") and Path(entry["config"]) not in paths:
        paths.append(Path(entry["config"]))
    return paths


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("approach", nargs="*", help="names or data folders, default all")
    parser.add_argument("--check", action="store_true",
                        help="check files and print sha256sum-compatible lines")
    args = parser.parse_args(argv)
    entries = yaml.safe_load(REGISTRY.read_text())["approaches"]
    wanted = set(args.approach)
    found = set()
    files = set()
    for entry in entries:
        names = {entry.get("data_folder"), entry.get("name")} - {None}
        found.update(names)
        if wanted and names.isdisjoint(wanted):
            continue
        paths = required_files(entry)
        files.update(paths)
        if not args.check:
            print(entry.get("data_folder") or entry["name"])
            for path in paths:
                print("  ", path)
            if not paths:
                print("   external runtime or kernel controller")
    if wanted - found:
        parser.error("unknown approaches: " + ", ".join(sorted(wanted - found)))
    if not args.check:
        return 0
    missing = []
    for path in sorted(files):
        local = ROOT / path
        if not local.is_file() or not local.stat().st_size:
            missing.append(path)
        else:
            print(f"{digest(local)}  {path}")
    for path in missing:
        print(f"Missing or empty: {path}", file=sys.stderr)
    return int(bool(missing))


if __name__ == "__main__":
    sys.exit(main())
