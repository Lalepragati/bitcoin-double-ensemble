
import subprocess
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).parent

def run_git(command):
    subprocess.run(
        command,
        cwd=PROJECT_DIR,
        check=True
    )

while True:
    try:
        run_git(["git", "add", "."])

        result = subprocess.run(
            ["git", "diff", "--cached", "--quiet"],
            cwd=PROJECT_DIR
        )

        if result.returncode != 0:
            run_git([
                "git", "commit",
                "-m", "Auto update: project changes"
            ])

            run_git(["git", "push", "origin", "main"])

            print("Successfully pushed changes to GitHub!")

    except Exception as e:
        print("Git error:", e)

    time.sleep(60)
