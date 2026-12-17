from pathlib import Path
from urllib.request import urlretrieve
import tarfile

# Dataset source
URL = "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz"

# Paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARCHIVE = DATA_DIR / "BSR_bsds500.tgz"
DATASET = DATA_DIR / "BSR" / "BSDS500" / "data"

# Create data directory
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Check if the dataset is already available
if (DATASET / "images").is_dir() and (DATASET / "groundTruth").is_dir():
    print("Dataset already available.")

else:
    # Download dataset
    print("Downloading BSDS500...")
    urlretrieve(URL, ARCHIVE)

    # Extract archive
    print("Extracting dataset...")

    with tarfile.open(ARCHIVE, "r:gz") as tar:
        tar.extractall(DATA_DIR, filter="data")

    print("Dataset downloaded successfully.")

# Verify dataset splits
for split in ["train", "val", "test"]:
    images = list((DATASET / "images" / split).glob("*.jpg"))
    print(f"{split}: {len(images)} images")