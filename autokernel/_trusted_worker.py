"""Fixed worker entry point. This script never reads or imports generated snapshots.

The -I flag isolates Python's import configuration, NOT the OS/GPU environment.
"""

from pathlib import Path
import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("Expected one run-directory path", file=sys.stderr)
        return 2
    # Only the project's known trusted Python source is available to import.
    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))
    from autokernel.trusted_adapter import run_trusted_fixture
    result = run_trusted_fixture(Path(args[0]))
    print(f"TRUSTED_FIXTURE_STATUS={result['status']}", flush=True)
    return 0 if result["status"] == "evaluated" else 1


if __name__ == "__main__":
    raise SystemExit(main())
