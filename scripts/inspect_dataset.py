from pathlib import Path
from collections import Counter
import json

import cv2


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "raw" / "ctvg_v2"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def inspect_dataset():

    if not DATASET.is_dir():
        raise FileNotFoundError(DATASET)

    images = sorted(
        p for p in DATASET.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    annotations = sorted(
        p for p in DATASET.rglob("*")
        if p.is_file()
        and p.suffix.lower() == ".json"
    )

    print("=" * 50)
    print("CTVG DATASET INSPECTION")
    print("=" * 50)

    print("Dataset:", DATASET)
    print("Images:", len(images))
    print("JSON files:", len(annotations))

    print("\nSample image paths:")

    for path in images[:5]:
        print(path.relative_to(DATASET))

    print("\nSample annotation paths:")

    for path in annotations[:5]:
        print(path.relative_to(DATASET))

    # Check image resolutions
    resolutions = Counter()
    broken_images = []

    for path in images:

        image = cv2.imread(str(path))

        if image is None:
            broken_images.append(str(path))
            continue

        height, width = image.shape[:2]
        resolutions[(width, height)] += 1

    print("\nImage resolutions:")

    for size, count in resolutions.items():
        print(size, ":", count)

    print("\nBroken images:", len(broken_images))

    # Check annotations
    labels = Counter()
    invalid_json = []
    total_objects = 0
    sample_printed = False

    for path in annotations:

        try:
            with path.open(
                "r", encoding="utf-8-sig"
            ) as file:
                data = json.load(file)

            image_info = data["image"]
            polygons = image_info["polygons"]

            if not isinstance(polygons, list):
                raise ValueError("Invalid polygons")

            if not sample_printed:
                print("\nSample JSON structure:")
                print(json.dumps(
                    data,
                    indent=2,
                    ensure_ascii=False
                )[:2000])

                sample_printed = True

            for polygon in polygons:

                label = polygon["label"]
                points = polygon["segmentation"]

                if len(points) < 3:
                    raise ValueError(
                        "Polygon has fewer than 3 points"
                    )

                labels[label] += 1
                total_objects += 1

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError
        ) as error:

            invalid_json.append(
                (str(path), str(error))
            )

    print("\nTotal objects counted:", total_objects)
    print("Invalid annotations:", len(invalid_json))

    print("\nLabels:")

    for label, count in labels.most_common():
        print(f"{label}: {count}")

    if invalid_json:
        print("\nSample annotation errors:")

        for item in invalid_json[:10]:
            print(item)

    if broken_images:
        print("\nSample broken images:")

        for item in broken_images[:10]:
            print(item)


if __name__ == "__main__":
    inspect_dataset()