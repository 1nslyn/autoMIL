"""Extract PRISM2-survival slide embeddings from Virchow2 tile features.

PRISM2-survival is a slide encoder, not a MIL aggregator to train: its
perceiver already does the attention pooling over tiles. So it is extracted
offline, once per slide, into the same ``features_<encoder>/`` layout every
other slide encoder uses -- after which the frozen-slide-embedding arm trains
only a head on top.

Input  : ``<features_base_dir>/features_virchow2/<slide_id>.h5``  ``features (N, 2560)``
Output : ``<features_base_dir>/features_prism2_survival/<slide_id>.h5``
         ``slide_feature (1, 2560)``

PRISM2-survival consumes Virchow2's **class token only**. TRIDENT stores
``cat([class_token, patch_tokens.mean(1)])``, so the CLS half is
``features[:, :1280]`` -- no re-extraction of tile features is needed.

Usage:
    uv run python benchmarks/scripts/extract_prism2_survival.py --dataset tcga_hnsc --gpu 0
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# The shim must be installed before the model's remote code is imported, since
# that code hard-imports flash_attn at module scope.
from autobench.compat.flash_attn_sdpa import install as install_flash_attn

_REPO = "paige-ai/Prism2-survival"
_CLS_DIM = 1280
_SRC_ENCODER = "features_virchow2"
_DST_ENCODER = "features_prism2_survival"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--dataset", help="dataset name or YAML path (resolves paths via autobench.config)",
    )
    src.add_argument(
        "--features-base-dir", help="explicit <...>/20x_224px_0px_overlap directory",
    )
    p.add_argument("--gpu", default="0", help="CUDA device index for CUDA_VISIBLE_DEVICES")
    p.add_argument(
        "--batch-tiles", type=int, default=0,
        help="if >0, cap tiles per slide (debug only; changes the embedding)",
    )
    p.add_argument("--limit", type=int, default=0, help="process at most N slides (debug)")
    p.add_argument(
        "--overwrite", action="store_true",
        help="re-extract slides that already have output",
    )
    return p.parse_args()


def _resolve_features_base_dir(args: argparse.Namespace) -> str:
    if args.features_base_dir:
        return args.features_base_dir
    from autobench.config import load_dataset_config

    return load_dataset_config(args.dataset).features_base_dir


def main() -> int:
    args = _parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    backend = install_flash_attn()
    print(f"flash_attn backend: {backend}")

    import glob

    import h5py
    import torch
    from transformers import AutoModel

    base = _resolve_features_base_dir(args)
    src_dir = os.path.join(base, _SRC_ENCODER)
    dst_dir = os.path.join(base, _DST_ENCODER)
    if not os.path.isdir(src_dir):
        print(f"ERROR: Virchow2 tile features not found: {src_dir}", file=sys.stderr)
        return 1
    os.makedirs(dst_dir, exist_ok=True)

    slides = sorted(glob.glob(os.path.join(src_dir, "*.h5")))
    if args.limit:
        slides = slides[: args.limit]
    print(f"source : {src_dir} ({len(slides)} slides)")
    print(f"target : {dst_dir}")

    model = AutoModel.from_pretrained(_REPO, trust_remote_code=True, dtype="auto")
    model = model.cuda().eval()

    done = skipped = failed = 0
    t0 = time.time()
    for i, src_path in enumerate(slides, 1):
        slide_id = os.path.basename(src_path)[: -len(".h5")]
        dst_path = os.path.join(dst_dir, f"{slide_id}.h5")
        if os.path.exists(dst_path) and not args.overwrite:
            skipped += 1
            continue
        try:
            with h5py.File(src_path, "r") as f:
                tiles = torch.from_numpy(f["features"][:])
            if tiles.ndim != 2 or tiles.shape[1] < _CLS_DIM:
                raise ValueError(
                    f"expected Virchow2 tile features (N, >={_CLS_DIM}), got {tuple(tiles.shape)}"
                )
            if args.batch_tiles:
                tiles = tiles[: args.batch_tiles]
            x = tiles[:, :_CLS_DIM].unsqueeze(0).cuda()
            mask = torch.ones(x.shape[:2], dtype=torch.int32, device=x.device)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                emb = model.get_survival_embedding(x, mask)
            vec = emb.float().cpu().numpy()  # (1, 2560)

            tmp_path = dst_path + ".tmp"
            with h5py.File(tmp_path, "w") as f:
                f.create_dataset("slide_feature", data=vec)
                f.attrs["source_encoder"] = "virchow2_cls"
                f.attrs["slide_encoder"] = _REPO
                f.attrs["n_tiles"] = int(tiles.shape[0])
            os.replace(tmp_path, dst_path)
            done += 1
        except Exception as exc:  # noqa: BLE001 - one bad slide must not kill the sweep
            failed += 1
            print(f"  FAILED {slide_id}: {type(exc).__name__}: {exc}", file=sys.stderr)

        if i % 25 == 0 or i == len(slides):
            rate = (time.time() - t0) / max(done, 1)
            print(f"  {i}/{len(slides)}  done={done} skipped={skipped} failed={failed}"
                  f"  {rate:.2f}s/slide")

    print(f"\nextracted={done} skipped={skipped} failed={failed} "
          f"elapsed={time.time() - t0:.0f}s")
    return 1 if failed and not done else 0


if __name__ == "__main__":
    raise SystemExit(main())
