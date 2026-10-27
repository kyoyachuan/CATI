#!/usr/bin/env python3
"""
Stage the base model's remote code and overlay the MISA inference changes.

The base model is loaded with trust_remote_code, so its modelling code ships
inside the repository. MISA modifies one of those files, which means the change
has to be applied to a specific revision. This script downloads that revision,
copies it to a local directory and replaces the modified files from overlay/.

    python prepare_base_model.py --out ./base_model

No weights are downloaded beyond the base model itself; the MISA checkpoint is
passed separately to evaluate.py.
"""

import argparse
import filecmp
import os
import shutil
import sys

BASE_REPO = "ByteDance/Sa2VA-1B"
BASE_REVISION = "1059a41774e0541f4d2a333ae8e9b97b64901f89"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="./base_model",
                   help="directory to stage the patched remote code in")
    p.add_argument("--overlay", default="./overlay",
                   help="directory of replacement files")
    p.add_argument("--repo", default=BASE_REPO)
    p.add_argument("--revision", default=BASE_REVISION)
    args = p.parse_args()

    from huggingface_hub import snapshot_download

    print(f"[info] fetching {args.repo} at {args.revision}")
    snapshot = snapshot_download(repo_id=args.repo, revision=args.revision)

    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    shutil.copytree(snapshot, args.out, symlinks=False)
    print(f"[info] staged to {args.out}")

    replaced = 0
    for name in sorted(os.listdir(args.overlay)):
        src = os.path.join(args.overlay, name)
        dst = os.path.join(args.out, name)
        if not os.path.isfile(src):
            continue
        if not os.path.exists(dst):
            sys.exit(f"[fatal] {name} is not part of {args.repo} at this "
                     "revision; the overlay does not match the base model")
        if filecmp.cmp(src, dst, shallow=False):
            print(f"[warn] {name} is identical to the base file")
        shutil.copy2(src, dst)
        print(f"[info] replaced {name}")
        replaced += 1

    if replaced == 0:
        sys.exit(f"[fatal] no files found in {args.overlay}")
    print(f"\n[done] {replaced} file(s) replaced. Pass --model-path {args.out} "
          "to evaluate.py")


if __name__ == "__main__":
    main()