import argparse
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CleanupCandidate:
    category: str
    path: Path
    size_bytes: int
    age_days: float


def _iter_candidates(
    category: str,
    directory: Path,
    older_than_days: int,
    keep_latest: int,
    now_ts: float,
) -> list[CleanupCandidate]:
    if not directory.exists():
        return []

    files = [path for path in directory.iterdir() if path.is_file()]
    files.sort(key=lambda path: path.stat().st_mtime, reverse=True)

    protected = {path.resolve() for path in files[:keep_latest]}
    cutoff_seconds = older_than_days * 86400
    candidates: list[CleanupCandidate] = []

    for path in files:
        stat = path.stat()
        age_days = (now_ts - stat.st_mtime) / 86400
        if path.resolve() in protected:
            continue
        if (now_ts - stat.st_mtime) < cutoff_seconds:
            continue
        candidates.append(
            CleanupCandidate(
                category=category,
                path=path,
                size_bytes=stat.st_size,
                age_days=age_days,
            )
        )
    return candidates


def collect_cleanup_candidates(
    base_dir: Path,
    older_than_days: int,
    keep_latest: int,
    include_uploads: bool,
    now_ts: float | None = None,
) -> list[CleanupCandidate]:
    now_ts = now_ts or time.time()
    directories = {
        "alerts": base_dir / "alerts",
        "recordings": base_dir / "recordings",
    }
    if include_uploads:
        directories["uploads"] = base_dir / "uploads"

    candidates: list[CleanupCandidate] = []
    for category, directory in directories.items():
        candidates.extend(
            _iter_candidates(
                category=category,
                directory=directory,
                older_than_days=older_than_days,
                keep_latest=keep_latest,
                now_ts=now_ts,
            )
        )
    return sorted(candidates, key=lambda item: item.path.stat().st_mtime)


def format_bytes(size_bytes: int) -> str:
    value = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f}{unit}"
        value /= 1024
    return f"{size_bytes}B"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dry-run or apply cleanup for local runtime artifacts."
    )
    parser.add_argument(
        "--older-than-days",
        type=int,
        default=14,
        help="Only delete files older than this many days. Default: 14.",
    )
    parser.add_argument(
        "--keep-latest",
        type=int,
        default=25,
        help="Always keep this many newest files per category. Default: 25.",
    )
    parser.add_argument(
        "--include-uploads",
        action="store_true",
        help="Also apply retention to backend/uploads.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete the candidate files. Default is dry-run.",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    candidates = collect_cleanup_candidates(
        base_dir=base_dir,
        older_than_days=args.older_than_days,
        keep_latest=args.keep_latest,
        include_uploads=args.include_uploads,
    )

    total_size = sum(candidate.size_bytes for candidate in candidates)
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(
        f"[cleanup] Mode={mode} older_than_days={args.older_than_days} "
        f"keep_latest={args.keep_latest} include_uploads={args.include_uploads}"
    )
    print(
        f"[cleanup] Found {len(candidates)} candidate files "
        f"totalling {format_bytes(total_size)}"
    )

    for candidate in candidates:
        print(
            f"[cleanup] {candidate.category}: {candidate.path.name} "
            f"age={candidate.age_days:.1f}d size={format_bytes(candidate.size_bytes)}"
        )
        if args.apply:
            candidate.path.unlink(missing_ok=True)

    if args.apply:
        print("[cleanup] Deletion complete.")
    else:
        print("[cleanup] No files deleted. Re-run with --apply to remove candidates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
