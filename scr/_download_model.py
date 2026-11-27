"""Download a pinned model revision from Hugging Face into the coursework data directory."""

import argparse
import os
from pathlib import Path


DATA_DIR = Path("/data/kuvshinnikov_v/coursework")


def download_model(repo_id, revision):
    parser = argparse.ArgumentParser(description=f"Download {repo_id} from Hugging Face.")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be downloaded.")
    args = parser.parse_args()

    hf_home = DATA_DIR / "huggingface"
    os.environ.setdefault("HF_HOME", str(hf_home))
    from huggingface_hub import snapshot_download

    model_dir = DATA_DIR / "models" / repo_id.split("/")[-1]
    # A preview of a new model can check the Hub cache without creating a model directory.
    local_dir = model_dir if model_dir.is_dir() or not args.dry_run else None
    result = snapshot_download(
        repo_id,
        revision=revision,
        local_dir=local_dir,
        cache_dir=hf_home / "hub",
        max_workers=2,
        token=False,
        endpoint="https://huggingface.co",
        dry_run=args.dry_run,
    )

    print(f"{repo_id}@{revision}\nTarget: {model_dir}")
    if args.dry_run:
        pending = [file for file in result if file.will_download]
        size_gib = sum(file.file_size or 0 for file in pending) / 1024**3
        print(f"Pending: {len(pending)} of {len(result)} files ({size_gib:.2f} GiB)")
        for file in pending:
            print(f"  {file.filename}")
    else:
        print(f"Model directory: {result}")
