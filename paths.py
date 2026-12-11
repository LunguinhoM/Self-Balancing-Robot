from pathlib import Path

# Folder where every file result is saved
OUTPUT_DIR = Path(__file__).resolve().parent / "results"


def output_path(filename):
    # Returns the full path of a file inside the results folder, creating the folder if needed
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR / filename