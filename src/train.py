"""Reproduce the two analyses independently, with a fresh process for each stage."""

import argparse
import subprocess
import sys

from . import ROOT, STUDIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=(*STUDIES, "all"), default="all")
    args = parser.parse_args()
    for study in STUDIES if args.study == "all" else (args.study,):
        stages = ["train", "report"]
        if study == "nhefs":
            stages.append("checks")
        stages.append("supplement")
        for stage in stages:
            module = f"studies.{study}.src.{stage}"
            print(f"\n--- {module} ---", flush=True)
            subprocess.run(
                [sys.executable, "-X", "utf8", "-m", module], check=True, cwd=ROOT
            )

    from .bundle import publish_local

    publish_local()


if __name__ == "__main__":
    main()
