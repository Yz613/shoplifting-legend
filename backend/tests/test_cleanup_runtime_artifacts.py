import time
from pathlib import Path

import cleanup_runtime_artifacts as cleanup


def write_file(path: Path, age_days: int, contents: str = "x") -> Path:
    path.write_text(contents)
    target_mtime = time.time() - (age_days * 86400)
    path.touch()
    path.chmod(0o644)
    Path(path).touch()
    import os

    os.utime(path, (target_mtime, target_mtime))
    return path


def test_collect_cleanup_candidates_keeps_newest_per_category(tmp_path):
    alerts = tmp_path / "alerts"
    recordings = tmp_path / "recordings"
    alerts.mkdir()
    recordings.mkdir()

    newest_alert = write_file(alerts / "newest.mp4", age_days=1)
    old_alert = write_file(alerts / "old.mp4", age_days=30)
    newest_recording = write_file(recordings / "newest_recording.mp4", age_days=2)
    old_recording = write_file(recordings / "old_recording.mp4", age_days=45)

    candidates = cleanup.collect_cleanup_candidates(
        base_dir=tmp_path,
        older_than_days=7,
        keep_latest=1,
        include_uploads=False,
        now_ts=time.time(),
    )

    candidate_paths = {candidate.path for candidate in candidates}
    assert newest_alert not in candidate_paths
    assert newest_recording not in candidate_paths
    assert old_alert in candidate_paths
    assert old_recording in candidate_paths


def test_collect_cleanup_candidates_optionally_includes_uploads(tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    old_upload = write_file(uploads / "upload.mp4", age_days=20)

    without_uploads = cleanup.collect_cleanup_candidates(
        base_dir=tmp_path,
        older_than_days=7,
        keep_latest=0,
        include_uploads=False,
        now_ts=time.time(),
    )
    with_uploads = cleanup.collect_cleanup_candidates(
        base_dir=tmp_path,
        older_than_days=7,
        keep_latest=0,
        include_uploads=True,
        now_ts=time.time(),
    )

    assert old_upload not in {candidate.path for candidate in without_uploads}
    assert old_upload in {candidate.path for candidate in with_uploads}
