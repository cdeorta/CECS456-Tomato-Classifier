from pathlib import Path


def image_key(path: Path):
    key = path.stem.lower().split("___")[-1]
    key = key.replace("_final_masked", "")
    key = key.split("copy")[0].strip()
    return key