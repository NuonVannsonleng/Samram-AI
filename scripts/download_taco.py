"""Download TACO images listed in an annotations file (parallel, resumable).

  python scripts/download_taco.py --ann data/taco/annotations.json --out data/taco/images [--size original|640] [--limit N]

Same result as TACO's own download.py (original bytes, batch_*/ folders), but with
several threads and retries. Re-run it to resume; finished files are skipped.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Python's default urllib user-agent is refused by the image host.
HEADERS = {"User-Agent": "samram-ai-dataset-download/1.0"}


def fetch(url: str, dest: Path, retries: int = 4) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        return "skipped"
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as r:
                data = r.read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return "downloaded"
        except Exception as exc:
            if attempt == retries - 1:
                return f"failed: {exc}"
            time.sleep(2 ** attempt)
    return "failed"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ann", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--size", choices=["original", "640"], default="original")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int)
    args = p.parse_args()

    images = sorted(json.loads(Path(args.ann).read_text(encoding="utf-8"))["images"], key=lambda i: i["id"])
    if args.limit:
        images = images[: args.limit]
    key = "flickr_url" if args.size == "original" else "flickr_640_url"
    out = Path(args.out)

    results: dict[str, int] = {}
    failed: list[str] = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, img[key], out / img["file_name"]): img["file_name"] for img in images}
        for i, fut in enumerate(as_completed(futures), 1):
            status = fut.result()
            kind = status.split(":")[0]
            results[kind] = results.get(kind, 0) + 1
            if kind == "failed":
                failed.append(f"{futures[fut]} ({status})")
            if i % 100 == 0 or i == len(futures):
                print(f"{i}/{len(futures)} {results}", flush=True)
    for f in failed[:20]:
        print("FAILED", f)
    if failed:
        print(f"{len(failed)} images failed; run the command again to retry them.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
