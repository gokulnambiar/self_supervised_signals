from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from urllib.request import Request, urlopen


BASE_URL = "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/MSL"
FILES = {
    "MSL_train.npy": f"{BASE_URL}/MSL_train.npy?download=true",
    "MSL_test.npy": f"{BASE_URL}/MSL_test.npy?download=true",
    "MSL_test_label.npy": f"{BASE_URL}/MSL_test_label.npy?download=true",
}


def download_file(url: str, destination: Path) -> None:
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle)
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the public MSL benchmark files into data/raw/MSL.")
    parser.add_argument(
        "--target-dir",
        default=Path(__file__).resolve().parent / "raw" / "MSL",
        type=Path,
        help="Directory that will contain MSL_train.npy, MSL_test.npy, and MSL_test_label.npy.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    target_dir = args.target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    expected_files = [target_dir / filename for filename in FILES]
    if all(path.exists() for path in expected_files):
        print(f"Dataset already available in {target_dir}")
        return 0

    try:
        for filename, url in FILES.items():
            destination = target_dir / filename
            print(f"Downloading {filename}")
            download_file(url, destination)
    except Exception as exc:  # noqa: BLE001
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1

    if not all(path.exists() for path in expected_files):
        print("Dataset download did not produce the expected files.", file=sys.stderr)
        return 1

    print(f"Dataset ready in {target_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
