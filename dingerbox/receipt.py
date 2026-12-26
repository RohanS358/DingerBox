"""Receipts: a small JSON file that ties an audit result to the exact bytes that were audited."""
from __future__ import annotations
import hashlib, json, os
from datetime import datetime, timezone

SUFFIX = ".dingerbox.json"


def sha256(path: str) -> str:
    with open(path, "rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()


def write_receipt(file: str, result, full: str, settings: dict, path: str | None = None) -> str:
    from . import __version__
    path = path or file + SUFFIX; name = lambda p: os.path.basename(os.path.normpath(p))      # names only: a receipt may be published
    r = dict(tool="DingerBox " + __version__, created=datetime.now(timezone.utc).isoformat(timespec="seconds"), file=name(file), sha256=sha256(file), source=name(full) if os.path.isabs(full) or os.path.exists(full) else full,
             verdict=result.verdict, ratio=result.ratio, p_value=result.p_value, real_gap=result.real_gap, reference_gap=result.reference_gap, copies=result.copies, prompts=result.prompts, tokens_scored=result.tokens_scored, settings=settings)
    with open(path, "w", encoding="utf-8") as f: json.dump(r, f, indent=2, ensure_ascii=False); f.write("\n")
    return path


def check(file: str, path: str | None = None) -> tuple[bool, str]:
    """(may this file be used, why). True only for the very bytes that passed an audit."""
    path = path or file + SUFFIX
    if not os.path.isfile(file): return False, f"{file} does not exist"
    if not os.path.isfile(path): return False, f"no receipt at {path}: the file has not been audited"
    try:
        with open(path, encoding="utf-8") as f: r = json.load(f)
        want, verdict = r["sha256"], r["verdict"]
    except (ValueError, KeyError, TypeError): return False, f"{path} is not a DingerBox receipt"
    if verdict != "PASS": return False, f"the audit of this file ended with {verdict}"
    if sha256(file) != want: return False, "the file has changed since it was audited"
    return True, f"unchanged since it passed the audit of {r.get('created', 'unknown date')}"
