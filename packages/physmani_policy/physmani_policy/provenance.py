import subprocess
from datetime import datetime
from pathlib import Path
from typing import List
from urllib.request import urlopen

def _ensure_git_safe_directories(repo_dirs: List[Path]) -> None:
    for repo_dir in repo_dirs:
        path = str(repo_dir.resolve())
        subprocess.run(
            ["git", "config", "--global", "--add", "safe.directory", path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    subprocess.run(
        ["git", "config", "--global", "--add", "safe.directory", "*"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _git_cmd(repo_dir: Path, *args: str) -> List[str]:
    return ["git", "-c", "safe.directory=*", "-C", str(repo_dir.resolve()), *args]


def _collect_git_status(repo_dir: Path, label: str) -> str:
    try:
        branch = subprocess.check_output(
            _git_cmd(repo_dir, "rev-parse", "--abbrev-ref", "HEAD"),
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
        commit = subprocess.check_output(
            _git_cmd(repo_dir, "log", "-1", "--pretty=format:%H %s"),
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
        diff = subprocess.check_output(
            _git_cmd(repo_dir, "diff", "HEAD"),
            text=True,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as e:
        stderr = e.stderr.decode().strip() if isinstance(e.stderr, bytes) else (e.stderr or "").strip()
        raise RuntimeError(
            f"Failed to get git status for {label} at {repo_dir}: {stderr or e}"
        ) from e

    lines = [
        f"=== {label} ===",
        f"Repo: {repo_dir}",
        f"Branch: {branch}",
        f"Commit: {commit}",
        "Diff against HEAD:",
        diff if diff else "No changes",
        "",
    ]
    return "\n".join(lines)


def _get_public_ip() -> str:
    ip_services = [
        "https://api.ipify.org",
        "https://checkip.amazonaws.com",
        "https://ipv4.icanhazip.com",
    ]
    errors = []
    for url in ip_services:
        try:
            with urlopen(url, timeout=10) as response:
                ip = response.read().decode("utf-8").strip()
            if ip:
                return ip
        except Exception as e:
            errors.append(f"{url}: {e}")
    raise RuntimeError(
        "Failed to get public IP address: " + "; ".join(errors)
    )

def log_environment_status(
    task_name: str,
    vis_save_dir: str,
    *,
    repo_root: Path,
):
    if not vis_save_dir:
        return

    repo_root = Path(repo_root).expanduser().resolve()
    repo_specs = [
        ("physmani", repo_root),
        ("rlbench", repo_root / "third_party" / "RLBench"),
        ("pyrep", repo_root / "third_party" / "PyRep"),
    ]
    _ensure_git_safe_directories([repo_dir for _, repo_dir in repo_specs])

    log_sections = []
    for label, repo_dir in repo_specs:
        log_sections.append(_collect_git_status(repo_dir, label))

    try:
        public_ip = _get_public_ip()
    except RuntimeError as error:
        public_ip = f"Unavailable: {error}"
        print(f"Warning: {public_ip}", flush=True)
    log_sections.append(f"=== Server IP ===\n{public_ip}\n")

    time_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = Path(vis_save_dir) / task_name / f"git_{time_stamp}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(log_sections))
    return