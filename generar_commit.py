from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent
sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
(root / "commit.tex").write_text(r"\texttt{" + sha + "}\n", encoding="utf-8")
print(sha)
