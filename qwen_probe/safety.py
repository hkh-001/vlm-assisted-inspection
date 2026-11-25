"""Safety checks that must pass before a run directory is created."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional

from .config import ConfigError

_RAW_DATA_DIRS = {"数据", "data", "datasets", ".git"}


def _find_git_root(start: Path) -> Optional[Path]:
    current = start.resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _git(root: Path, args) -> subprocess.CompletedProcess:
    git = shutil.which("git")
    if not git:
        raise ConfigError("未找到 git，无法确认 .gitignore 是否生效")
    return subprocess.run(
        [git, *args],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )


def assert_output_ignored(out_dir: Path, cwd: Path) -> None:
    """Refuse to create output under a Git repo unless it is git-ignored.

    Paths outside the repository are not guarded because they are not under
    version control. Raw-data and .git directories inside the repository are
    always refused.
    """

    out = out_dir.resolve()
    cwd = cwd.resolve()

    git_root = _find_git_root(cwd)
    if git_root is None:
        return

    try:
        relative = out.relative_to(git_root)
    except ValueError:
        return

    if relative.parts and relative.parts[0] in _RAW_DATA_DIRS:
        raise ConfigError(f"拒绝写入原始数据或仓库目录：{out}")

    result = _git(git_root, ["check-ignore", "-q", "--no-index", "--", str(relative)])

    if result.returncode == 0:
        return
    if result.returncode == 1:
        raise ConfigError(
            f"输出目录未被 .gitignore 忽略：{out}；"
            "请先确认 .gitignore 生效，再创建 runs 输出"
        )
    raise ConfigError(f"git check-ignore 失败：{result.stderr.strip()}")
