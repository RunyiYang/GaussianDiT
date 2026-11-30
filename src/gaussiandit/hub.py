"""Model directories in the Hugging Face format: config.json + model.safetensors, local or on the Hub.

    GaussianDiT/GaussianDiT-B            (Hub repo, or a local directory with the same layout)
    ├── config.json, model.safetensors    GaussianDiT (flow Transformer) + latent normalisation
    └── vae/config.json, vae/model.safetensors   GaussianVAE

Every loader accepts a Hub repo id or a local directory (and `subfolder` / `revision`, as in transformers).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"


def resolve_file(path_or_repo: str | Path, filename: str, subfolder: str | None = None, revision: str | None = None,
                 **hub_kwargs) -> Path:
    """A file of a local model directory, or downloaded (and cached) from a Hugging Face Hub repo."""
    local = Path(path_or_repo)
    if local.is_dir():
        f = local/subfolder/filename if subfolder else local/filename
        if not f.is_file():
            raise FileNotFoundError(f)
        return f
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=str(path_or_repo), filename=filename, subfolder=subfolder, revision=revision,
                                **hub_kwargs))


def has_file(path_or_repo: str | Path, filename: str, subfolder: str | None = None, revision: str | None = None,
             **hub_kwargs) -> bool:
    try:
        resolve_file(path_or_repo, filename, subfolder, revision, **hub_kwargs)
        return True
    except Exception:  # noqa: BLE001 - missing file, missing repo or no network: the caller falls back
        return False


def load_pretrained(path_or_repo: str | Path, subfolder: str | None = None, revision: str | None = None,
                    device: str | torch.device = "cpu", **hub_kwargs) -> tuple[dict, dict]:
    """(config dict, state dict) of a model directory."""
    from safetensors.torch import load_file
    config = json.loads(resolve_file(path_or_repo, CONFIG_NAME, subfolder, revision, **hub_kwargs).read_text())
    state = load_file(resolve_file(path_or_repo, WEIGHTS_NAME, subfolder, revision, **hub_kwargs), device=str(device))
    return config, state


def save_pretrained(directory: str | Path, config: dict, state_dict: dict) -> None:
    """Write config.json and model.safetensors (float tensors as stored, contiguous)."""
    from safetensors.torch import save_file
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    (d/CONFIG_NAME).write_text(json.dumps(config, indent=2) + "\n")
    save_file({k: v.detach().cpu().contiguous() for k, v in state_dict.items()}, str(d/WEIGHTS_NAME),
              metadata={"format": "pt"})
