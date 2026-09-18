import sys

from slg_eeg.cli import main

if __name__ == "__main__":
    sys.argv.insert(1, "verify-installation")
    main()
