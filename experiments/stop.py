"""Stop a running experiment by updating its status file."""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def main():
    parser = argparse.ArgumentParser(description="Stop an experiment run")
    parser.add_argument("--run-id", required=True, help="Run ID to stop")
    args = parser.parse_args()

    run_dir = Path("runs") / args.run_id
    status_file = run_dir / "status.json"

    if not status_file.exists():
        print(f"Run {args.run_id} not found at {run_dir}")
        return

    with open(status_file) as f:
        status = json.load(f)

    if status.get("status") in ("COMPLETED", "STOPPED"):
        print(f"Run {args.run_id} already {status['status']}.")
        return

    status["status"] = "STOPPED"
    status["stopped_at"] = datetime.now(timezone.utc).isoformat()
    status["last_update"] = status["stopped_at"]

    with open(status_file, "w") as f:
        json.dump(status, f, indent=2)

    print(f"Run {args.run_id} marked as STOPPED.")
    print("Note: The background process may still be running. It will stop at the next checkpoint.")


if __name__ == "__main__":
    main()
