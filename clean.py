# clean.py
"""
Clean all generated outputs (checkpoints and optionally images).

Examples:
    python clean.py
    python clean.py --clean_images
"""

import argparse
from gcn_cora.utils import clean_outputs

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean_images", action="store_true",
                        help="If set, remove both checkpoints AND images.")
    args = parser.parse_args()

    clean_outputs(clean_images=args.clean_images)

if __name__ == "__main__":
    main()
