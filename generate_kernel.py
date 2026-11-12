"""Default native Dr. Kernel generation; old experiment is generate_kernel_legacy.py."""
import sys
from autokernel.drkernel import main

if __name__ == "__main__":
    raise SystemExit(main(["generate", *sys.argv[1:]]))
