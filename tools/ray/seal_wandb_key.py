"""Seal the local W&B API key with a Ray worker's public key for ``tools/ray/job.sh train``.

The job's command line is visible on the Ray dashboard, so the key is passed as RSA-OAEP
ciphertext that only the worker that printed the public key during ``probe`` can open.

    python tools/ray/seal_wandb_key.py worker-public.pem
"""
import argparse
import base64
import os
import sys
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding


def api_key() -> str:
    key = os.environ.get("WANDB_API_KEY")
    if key:
        return key
    import wandb

    key = wandb.Api().api_key
    if not key:
        sys.exit("No W&B key: run `wandb login` or set WANDB_API_KEY")
    return key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("public_key", type=Path, help="PEM printed by `job.sh probe`")
    args = parser.parse_args()
    public = serialization.load_pem_public_key(args.public_key.read_bytes())
    oaep = padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None)
    print(base64.b64encode(public.encrypt(api_key().encode(), oaep)).decode())


if __name__ == "__main__":
    main()
