import subprocess
import sys

def run_step(args):
    print(f"\n>>> Eseguo: {' '.join(args)}")
    subprocess.run([sys.executable, *args], check=True)

if __name__ == "__main__":
    run_step(["run.py", "validate"])
    run_step(["run.py", "test"])
    run_step(["figures.py"])
    print("\nFinito! Controlla results/report.pdf")
