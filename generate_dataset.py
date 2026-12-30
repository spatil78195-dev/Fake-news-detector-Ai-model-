"""
generate_dataset.py
-------------------
DEPRECATED in Phase 2.

Synthetic data generation has been disabled because training a fake news
detector on synthetic stubs causes severe overfitting and misleading metrics.

Use real, human-labelled datasets instead:
  1. Download WELFake (e.g. WELFake_Dataset.csv) into dataset/
  2. Download IFND (e.g. IFND.csv) into dataset/
  3. Run:
       python train_model.py --welfake dataset/WELFake_Dataset.csv --ifnd dataset/IFND.csv
"""

import sys


def main() -> None:
    print(
        "ERROR: Synthetic dataset generation is disabled.\n"
        "Please download real labelled datasets (WELFake and IFND) into dataset/\n"
        "and train with:\n"
        "  python train_model.py --welfake dataset/WELFake_Dataset.csv --ifnd dataset/IFND.csv",
        file=sys.stderr,
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
