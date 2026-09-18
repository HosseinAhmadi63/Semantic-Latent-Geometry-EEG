import sys

from slg_eeg.cli import main

if __name__ == "__main__":
    sys.argv[1:1] = ["all", "--config", "configs/paper.yaml"]
    main()
