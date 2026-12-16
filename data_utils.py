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

CLASSES = [
    "Tomato___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
]


def collect_records(root: Path, leaf_map: dict):
    records = []

    for label, class_name in enumerate(CLASSES):
        folder = root / "color" / class_name

        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue

            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            group = leaf_group(path, class_name, leaf_map)

            if group is None:
                continue

            records.append({
                "path": str(path.relative_to(root)),
                "label": label,
                "group": group,
            })

    return records