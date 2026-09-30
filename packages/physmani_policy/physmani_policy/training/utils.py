import subprocess
from pathlib import Path


def log_git_status(log_file: Path) -> None:
    """
    Logs the current Git status, branch, latest commit, and full diff against HEAD to a log file.

    Args:
        log_file (Path): Path to the log file where the Git status will be written.

    Returns:
        None
    """
    try:
        # Ensure the log directory exists
        log_file.parent.mkdir(parents=True, exist_ok=True)

        with open(log_file, "w") as f:
            # Write the current branch name
            branch_name = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
            f.write(f"Branch: {branch_name}\n")

            # Write the latest commit hash and message
            latest_commit = subprocess.check_output(["git", "log", "-1", "--pretty=format:%H %s"], text=True).strip()
            f.write(f"Latest Commit: {latest_commit}\n")

            # Write the full diff against HEAD
            diff_process = subprocess.Popen(
                ["git", "diff", "HEAD"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            stdout, stderr = diff_process.communicate()

            f.write("Diff against HEAD:\n")
            if stdout:
                f.write(stdout)
            else:
                f.write("No changes\n")

            if stderr:
                print(f"Error while generating diff: {stderr}")

        print(f"Git status and diff logged to {log_file}")
    except subprocess.CalledProcessError as e:
        print(f"Error executing Git command: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")
    return


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
