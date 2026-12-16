import hashlib
from sklearn.model_selection import train_test_split
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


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

def split_records(records, seed=42):
    split_records_list = []

    for label in range(len(CLASSES)):
        class_records = [
            record for record in records
            if record["label"] == label
        ]

        groups = sorted({
            record["group"] for record in class_records
        })

        train_groups, remaining_groups = train_test_split(
            groups,
            test_size=0.30,
            random_state=seed,
        )

        val_groups, test_groups = train_test_split(
            remaining_groups,
            test_size=0.50,
            random_state=seed,
        )

        group_splits = {}

        for group in train_groups:
            group_splits[group] = "train"

        for group in val_groups:
            group_splits[group] = "val"

        for group in test_groups:
            group_splits[group] = "test"

        for record in class_records:
            split_records_list.append({
                **record,
                "split": group_splits[record["group"]],
            })

    return split_records_list

def find_duplicates(root: Path, records):
    seen = {}
    duplicates = []

    for record in records:
        path = root / record["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        if digest in seen:
            duplicates.append((seen[digest], record))
        else:
            seen[digest] = record

    return duplicates

def get_transform(training=False, image_size=64):
    operations = [
        transforms.Resize((image_size, image_size)),
    ]

    if training:
        operations.extend([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
        ])

    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5),
        ),
    ])

    return transforms.Compose(operations)

class LeafDataset(Dataset):
    def __init__(self, root, records, split, transform=None):
        self.root = root
        self.records = [
            record for record in records
            if record["split"] == split
        ]
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        with Image.open(self.root / record["path"]) as image:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, record["label"]