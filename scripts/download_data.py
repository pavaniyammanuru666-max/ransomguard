"""Downloads EMBER2024 Win64 training data (features and labels only, no programs)."""
from pathlib import Path
import thrember

TARGET = Path(__file__).resolve().parents[1] / "data" / "raw"
TARGET.mkdir(parents=True, exist_ok=True)

thrember.download_dataset(str(TARGET), file_type="Win64", split="train")
print("Saved to", TARGET)