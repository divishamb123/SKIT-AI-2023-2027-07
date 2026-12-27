"""
download_image_weights.py — Fetches the three released detectors used by the ensemble

Member: Divisha Manak Bohra (23ESKCA038)

    CNNDetection  https://github.com/peterwang512/CNNDetection (CC BY-NC-SA 4.0,
                  non-commercial use only)
    Grag2021 LDM  https://github.com/grip-unina/DMimageDetection (Apache-2.0)
    Community Forensics  https://huggingface.co/OwensLab/commfor-model-384 (MIT)

The links are the ones published by those repositories. Each file is checked against a
pinned SHA-256 before it is loaded, then stored with only its network weights.
"""

import argparse
import hashlib
from pathlib import Path
import sys
import tempfile
from typing import Dict
import urllib.request
import zipfile

import certifi
from safetensors.torch import load_file
import ssl
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_detector.config import (  # noqa: E402
    CNNDETECTION_CHECKPOINT,
    COMMUNITY_FORENSICS_CHECKPOINT,
    GRAG2021_CHECKPOINT,
)

WEIGHTS = [
    {
        "url": "https://www.dropbox.com/s/2g2jagq2jn1fd0i/blur_jpg_prob0.5.pth?dl=1",
        "member": None,
        "sha256": "3533f3e58a3b82215f21197f2faf4e99b911ec42a4a6e2d7823e04d5f3fd245a",
        "target": CNNDETECTION_CHECKPOINT,
    },
    {
        "url": "https://drive.usercontent.google.com/download"
        "?id=1sAoAuOGCWS4dAMBhDkRHgBf4SgBgvkVf&export=download&confirm=t",
        "member": "weights/Grag2021_latent/model_epoch_best.pth",
        "sha256": "0168451e84a2a35d0b141ad4f2e361a74efdd06eb8d11434087f8a0bb6e3abad",
        "target": GRAG2021_CHECKPOINT,
    },
    {
        "url": "https://huggingface.co/OwensLab/commfor-model-384/resolve/"
        "6076002bf0d9dd37537f965ee2f06f826c333b61/model.safetensors",
        "member": None,
        "sha256": "b89f36275f3bf5e2b040eee36597a8f19db051bff9a473a9cf7b2466284fb387",
        "target": COMMUNITY_FORENSICS_CHECKPOINT,
    },
]

# Community Forensics was saved with timm layer names; the service uses torchvision's ViT.
VIT_NAMES = (
    ("vit.cls_token", "class_token"),
    ("vit.pos_embed", "encoder.pos_embedding"),
    ("vit.patch_embed.proj.", "conv_proj."),
    ("vit.blocks.", "encoder.layers.encoder_layer_"),
    ("vit.norm.", "encoder.ln."),
    ("vit.head.", "heads.head."),
    (".norm1.", ".ln_1."),
    (".norm2.", ".ln_2."),
    (".attn.qkv.", ".self_attention.in_proj_"),
    (".attn.proj.", ".self_attention.out_proj."),
    (".mlp.fc1.", ".mlp.0."),
    (".mlp.fc2.", ".mlp.3."),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path) -> None:
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, context=context) as r, open(target, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)


def read_weights(source: Path, target: Path) -> Dict[str, torch.Tensor]:
    """Network weights under the names that the service's models use."""
    if target != COMMUNITY_FORENSICS_CHECKPOINT:
        state = torch.load(source, map_location="cpu", weights_only=True)["model"]
        return {k.removeprefix("module."): v for k, v in state.items()}
    renamed = {}
    for name, value in load_file(source).items():
        for old, new in VIT_NAMES:
            name = name.replace(old, new)
        renamed[name] = value
    return renamed


def install(source: Path, expected: str, target: Path) -> None:
    """Verify the original file, then keep only the network weights."""
    actual = sha256(source)
    if actual != expected:
        raise SystemExit(f"Checksum mismatch for {target.name}: {actual}")
    state = read_weights(source, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "source_sha256": expected}, target)
    print(f"Installed {target} ({target.stat().st_size / 1e6:.0f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-dir",
        type=Path,
        help="Use original files already downloaded here, matched by checksum",
    )
    args = parser.parse_args()
    local = {}
    if args.from_dir:
        local = {
            sha256(p): p
            for p in sorted(args.from_dir.rglob("*"))
            if p.suffix in {".pth", ".safetensors"}
        }

    for item in WEIGHTS:
        if item["target"].is_file():
            print(f"Already installed: {item['target']}")
            continue
        if item["sha256"] in local:
            install(local[item["sha256"]], item["sha256"], item["target"])
            continue
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "download"
            print(f"Downloading {item['target'].name} ...", flush=True)
            download(item["url"], source)
            if item["member"]:
                with zipfile.ZipFile(source) as z:
                    source = Path(z.extract(item["member"], tmp))
            install(source, item["sha256"], item["target"])


if __name__ == "__main__":
    main()
