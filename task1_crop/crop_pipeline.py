import cv2
import numpy as np
import os
import json

DATA_PATH = "data"
OUTPUT_PATH = "outputs/crops.geojson"


def get_image_paths():
    return [os.path.join(DATA_PATH, f) for f in os.listdir(DATA_PATH) if f.endswith("_sat.jpg")][:3]


def extract_crop_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])

    return cv2.inRange(hsv, lower_green, upper_green)


def calculate_health(image, mask):
    R = image[:, :, 2].astype(float)
    G = image[:, :, 1].astype(float)

    health = (G - R) / (G + R + 1e-5)
    return float(np.mean(health[mask > 0]))


def classify_crop(health):
    if health > 0.2:
        return "healthy_crop"
    elif health > 0.05:
        return "moderate_crop"
    else:
        return "stressed_crop"


def pixel_to_latlon(x, y):
    lat = 20.0 + y * 0.0001
    lon = 77.0 + x * 0.0001
    return [lon, lat]


def detect_change(mask1, mask2):
    m1 = mask1 > 0
    m2 = mask2 > 0

    diff = np.logical_xor(m1, m2)

    return float(np.sum(diff) / diff.size)


def compute_iou(pred_mask, true_mask):
    pred = pred_mask > 0
    true = true_mask > 0

    intersection = np.logical_and(pred, true).sum()
    union = np.logical_or(pred, true).sum()

    return float(intersection / (union + 1e-6))


def main():
    os.makedirs("outputs", exist_ok=True)

    features = []
    masks = []

    image_paths = get_image_paths()

    for path in image_paths:
        print("Processing:", path)

        img = cv2.imread(path)
        img = cv2.resize(img, (256, 256))

        mask = extract_crop_mask(img)
        masks.append(mask)

        health = calculate_health(img, mask)
        crop_type = classify_crop(health)

        ys, xs = np.where(mask > 0)

        if len(xs) == 0:
            continue

        xmin, xmax = xs.min(), xs.max()
        ymin, ymax = ys.min(), ys.max()

        coords = [
            pixel_to_latlon(xmin, ymin),
            pixel_to_latlon(xmax, ymin),
            pixel_to_latlon(xmax, ymax),
            pixel_to_latlon(xmin, ymax),
            pixel_to_latlon(xmin, ymin)
        ]

        mask_path = path.replace("_sat.jpg", "_mask.png")

        if os.path.exists(mask_path):
            gt_mask = cv2.imread(mask_path, 0)
            gt_mask = cv2.resize(gt_mask, (256, 256))
            iou = compute_iou(mask, gt_mask)
            print("IoU:", round(iou, 3))
        else:
            iou = None

        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [coords]
            },
            "properties": {
                "crop_type": crop_type,
                "confidence": 0.75,
                "health_index": health,
                "area_pixels": int(np.sum(mask > 0)),
                "bbox_latlon": coords,
                "iou_score": iou
            }
        }

        features.append(feature)

        print("Type:", crop_type, "| Health:", round(health, 3))

    if len(masks) >= 2:
        change_score = detect_change(masks[0], masks[1])
        print("Change Score:", round(change_score, 3))

        for f in features:
            f["properties"]["change_score"] = change_score

    geojson = {
        "type": "FeatureCollection",
        "features": features
    }

    with open(OUTPUT_PATH, "w") as f:
        json.dump(geojson, f)

    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
