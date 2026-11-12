"""Native Dr. Kernel repair; requires --parent and independently produced --feedback."""
import sys
from autokernel.drkernel import main

if __name__ == "__main__":
    if "--parent" not in sys.argv or "--feedback" not in sys.argv:
        raise SystemExit("Required: --parent RUN/candidate.py --feedback RUN/native_result.json --output NEW_RUN")
    raise SystemExit(main(["generate", *sys.argv[1:]]))
