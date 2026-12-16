from pathlib import Path


def image_key(path: Path):
    key = path.stem.lower().split("___")[-1]
    key = key.replace("_final_masked", "")
    key = key.split("copy")[0].strip()
    return key

def leaf_group(path: Path, class_name: str, leaf_map: dict):
    key = image_key(path)

    matches = {
        group for group in leaf_map.get(key, [])
        if group.startswith(class_name + ":::")
    }

    if len(matches) == 1:
        return next(iter(matches))

    return None