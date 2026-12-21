"""it coordinates two existing scripts and ensures they execute in the correct order.
"""
from __future__ import annotations

import argparse #ci arg 
import subprocess #Runs other Python scripts from this script.
import sys #Gets the current Python interpreter and exits with a status code.
import tempfile #Creates temporary files and folders
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "jobstack_final.db"


def run(cmd: list[str]) -> int:
    print(f"\n$ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=ROOT).returncode
#runs ci commands

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(DEFAULT_DB), help="output SQLite file (default: data/jobstack_final.db)")
    ap.add_argument("--skip-verify", action="store_true", help="only build, do not run the verifier")
    args = ap.parse_args(argv)

    py = sys.executable
    if run([py, "-m", "src.database.load_database", "--db", args.db]) != 0:
        print("\nBUILD FAILED: load_database reported an error.")
        return 1

    if not args.skip_verify:
        with tempfile.TemporaryDirectory() as tmp:
            report = str(Path(tmp) / "verification_report.md")
#we built a temp directory bcz we don't want every deployment run to overwrite every committed report
            if run([py, "-m", "src.database.verify_database", "--db", args.db, "--report", report]) != 0:
                print("\nBUILD FAILED: verify_database reported a failed check.")
                return 1

    size_kb = Path(args.db).stat().st_size / 1024 #.stat().st_size gets the database file size in bytes.
    print(f"\nOK: database ready at {args.db} ({size_kb:,.0f} KB)")
    return 0 


if __name__ == "__main__":#sys.exit() passes the returned status code to the operating system.
    sys.exit(main())
