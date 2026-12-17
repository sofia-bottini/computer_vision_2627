import subprocess
import sys

def run_step(args):
    print(f"\n>>> Eseguo: {' '.join(args)}")
    subprocess.run([sys.executable, *args], check=True)

if __name__ == "__main__":
    run_step(["run.py", "validate"])
    run_step(["run.py", "test"])
    run_step(["figures.py"])
    run_step([
        "report.py",
        "--author", "Il Tuo Nome",
        "--repository", "https://github.com/TUO-USER/TUO-REPO",
        "--notes", "discussion.json",
    ])
    print("\nFatto! Controlla results/report.pdf")