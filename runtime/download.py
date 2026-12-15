"""Public Hugging Face downloads with verified LFS sidecars for repeat launches."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DOWNLOAD_WORKERS = 5


@dataclass(frozen=True)
class Artifact:
    rfilename: str
    size: int
    sha256: str
    source_repo: str | None = None
    source_revision: str | None = None


def _receipt_path(dest: Path) -> Path:
    return dest.with_name(dest.name + ".lfs-verified.json")


def _load_valid_receipt(dest: Path, art: Artifact) -> dict | None:
    rp = _receipt_path(dest)
    if not rp.is_file() or not dest.is_file():
        return None
    try:
        data = json.loads(rp.read_text(encoding="utf-8"))
        st = dest.stat()
    except json.JSONDecodeError:
        return None
    if (
        data.get("rfilename") == art.rfilename
        and data.get("size") == art.size
        and st.st_size == art.size
        and data.get("mtime_ns") == st.st_mtime_ns
        and data.get("ino") == st.st_ino
        and data.get("mode") == "sha256"
        and data.get("hash") == art.sha256
    ):
        return data
    return None


def _write_receipt(dest: Path, art: Artifact, digest: str) -> None:
    st = dest.stat()
    payload = {
        "rfilename": art.rfilename,
        "size": art.size,
        "mtime_ns": st.st_mtime_ns,
        "ino": st.st_ino,
        "hash": digest,
        "mode": "sha256",
    }
    _receipt_path(dest).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def download_artifact(pins: dict, art: Artifact, directory: Path) -> Path:
    dest = directory / art.rfilename
    if _load_valid_receipt(dest, art):
        return dest
    existing = dest.is_file()
    if not existing:
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id=art.source_repo or pins["repo_id"],
            filename=art.rfilename,
            revision=art.source_revision or pins["sha"],
            local_dir=directory,
            token=False,
        )
    with dest.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if dest.stat().st_size != art.size or digest != art.sha256:
        if not existing:
            dest.unlink()
        raise ValueError(f"LFS SHA-256 or size mismatch: {dest}")
    _write_receipt(dest, art, digest)
    return dest
