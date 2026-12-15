"""M22 check: push a packed dataset to a private Hub repo, pull it back, stream it over hf://.

    HF_TOKEN=... uv run python benchmarks/hub_real.py data/so101_gsx you/gripstream-m22-check

Needs a Hugging Face token with write access (HF_TOKEN or `hf auth login`). The script:

1. pushes the dataset to the repo as private (created if missing) and times it;
2. pushes again and checks that nothing is uploaded and no commit is made;
3. pulls it into a temporary folder, checks every content hash, and compares the fingerprint
   with the local dataset;
4. streams the repo over `hf://` with a cold cache and checks that sampled frames
   equal the local copy, then times a warm-cache pass.

Results go to `benchmarks/results/m22_hub_<name>.json`. `--delete` removes the repo at the end.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.hub import pull, push
from gripstream.loader import GsxFrameDataset

HERE = Path(__file__).resolve().parent


def same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a.keys() != b.keys():
        return False
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.shape != y.shape or not np.array_equal(x, y):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("repo", help="namespace/name of a dataset repo to create or update")
    ap.add_argument("--samples", type=int, default=400, help="samples compared over hf://")
    ap.add_argument("--chunk-len", type=int, default=16)
    ap.add_argument("--delete", action="store_true", help="delete the repo at the end")
    args = ap.parse_args()
    local_manifest = json.loads((args.dataset / "manifest.json").read_text())
    res: dict[str, Any] = {"dataset": str(args.dataset), "repo": args.repo}

    t = time.perf_counter()
    r = push(args.dataset, args.repo, private=True)
    res["push"] = {
        "seconds": round(time.perf_counter() - t, 1),
        "files": len(r.uploaded),
        "bytes": r.bytes,
        "commit": r.commit,
    }
    print("push", res["push"])
    again = push(args.dataset, args.repo, private=True)
    res["repush_uploaded"] = len(again.uploaded)
    res["repush_commit_unchanged"] = again.commit in (None, r.commit)
    print("re-push uploaded", len(again.uploaded), "files; commit unchanged:", again.commit)

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "pulled"
        t = time.perf_counter()
        m = pull(args.repo, out)  # verify=True: every episode hash is recomputed
        res["pull"] = {"seconds": round(time.perf_counter() - t, 1), "hashes_ok": True}
        res["fingerprint_local"] = local_manifest.get("fingerprint")
        res["fingerprint_pulled"] = m.get("fingerprint")
        res["fingerprint_equal"] = m.get("fingerprint") == local_manifest.get("fingerprint")
        print("pull", res["pull"], "fingerprint equal:", res["fingerprint_equal"])

        url = f"hf://datasets/{args.repo}"
        local = GsxFrameDataset(args.dataset, chunk_len=args.chunk_len)
        remote = GsxFrameDataset(url, chunk_len=args.chunk_len, cache_dir=Path(tmp) / "cache")
        res["stream_url"] = remote.ds.url
        idx = np.random.default_rng(0).choice(len(local), min(args.samples, len(local)), False)
        t = time.perf_counter()
        bad = [int(i) for i in idx if not same(local[int(i)], remote[int(i)])]
        cold = time.perf_counter() - t
        t = time.perf_counter()
        for i in idx:
            remote[int(i)]
        warm = time.perf_counter() - t
        res["stream"] = {
            "samples": len(idx),
            "mismatches": len(bad),
            "cold_samples_per_s": round(len(idx) / cold, 1),
            "warm_samples_per_s": round(len(idx) / warm, 1),
        }
        print("stream", res["stream"])

    if args.delete:
        from huggingface_hub import HfApi

        HfApi().delete_repo(args.repo, repo_type="dataset")
        res["deleted"] = True
    path = HERE / "results" / f"m22_hub_{local_manifest['name']}.json"
    path.write_text(json.dumps(res, indent=2) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
