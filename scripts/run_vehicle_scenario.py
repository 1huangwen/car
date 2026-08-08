from __future__ import annotations

import argparse
import json
from pathlib import Path

from tests.scenarios.runner import run_scenario, status_matrix, write_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one vehicle scenario through public APIs")
    parser.add_argument("scenario", nargs="?", default="fatigue_driving_hotel")
    parser.add_argument("--output", default="tests/scenarios/reports")
    parser.add_argument("--matrix", action="store_true")
    args = parser.parse_args()
    if args.matrix:
        print(json.dumps(status_matrix(), ensure_ascii=False, indent=2))
        return 0
    report = run_scenario(args.scenario)
    paths = write_report(report, Path(args.output))
    print(json.dumps({"status": report["preflight"]["status"], "json": str(paths[0]), "markdown": str(paths[1])}, ensure_ascii=False))
    return 0 if report["preflight"]["status"] in {"READY", "SKIPPED"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
