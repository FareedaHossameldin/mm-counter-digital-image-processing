import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog
import time

def convert_to_hsv(image):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return hsv_image


def apply_gaussian_filter(image):
    blur = cv2.GaussianBlur(image, (5, 5), 0)
    return blur

start_time = time.perf_counter()
def preprocess_image(image):

    if image is None:
        raise ValueError("Image not found!")

    blur = apply_gaussian_filter(image)

    return blur


COLOR_RANGES = {
    "red": {
        "hue": [(0, 8), (165, 179)],
        "s_min": 90,
        "v_min": 70
    },

    "orange": {
        "hue": [(9, 19)],
        "s_min": 110,
        "v_min": 100
    },

    "yellow": {
        "hue": [(20, 36)],
        "s_min": 90,
        "v_min": 100
    },

    "green": {
        "hue": [(37, 85)],
        "s_min": 70,
        "v_min": 60
    },

    "blue": {
        "hue": [(86, 125)],
        "s_min": 90,
        "v_min": 60
    }
}

FOREGROUND_S_MIN = 80

OPEN_KERNEL_SIZE = 11
CLOSE_KERNEL_SIZE = 7
KERNEL_SHAPE = "ellipse"
MIN_BLOB_AREA = 800


def in_range(hsv, hue_ranges, s_min, v_min):

    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    hue_ok = np.zeros(h.shape, dtype=bool)

    for lo, hi in hue_ranges:
        hue_ok |= (h >= lo) & (h <= hi)

    mask = hue_ok & (s >= s_min) & (v >= v_min)

    return mask.astype(np.uint8) * 255


def make_kernel(size, shape=KERNEL_SHAPE):

    if shape == "rect":
        return np.ones((size, size), dtype=bool)

    r = size // 2

    y, x = np.ogrid[-r:r + 1, -r:r + 1]

    return (x * x + y * y) <= r * r


def _slide(mask_bool, kernel, combine, pad_value):

    kh, kw = kernel.shape

    ry, rx = kh // 2, kw // 2

    H, W = mask_bool.shape

    padded = np.pad(
        mask_bool,
        ((ry, ry), (rx, rx)),
        mode="constant",
        constant_values=pad_value
    )

    result = None

    for dy in range(kh):
        for dx in range(kw):

            if not kernel[dy, dx]:
                continue

            window = padded[dy:dy + H, dx:dx + W]

            result = (
                window.copy()
                if result is None
                else combine(result, window)
            )

    return result


def erode(mask, kernel):

    out = _slide(
        mask > 0,
        kernel,
        np.logical_and,
        pad_value=0
    )

    return out.astype(np.uint8) * 255


def dilate(mask, kernel):

    out = _slide(
        mask > 0,
        kernel,
        np.logical_or,
        pad_value=0
    )

    return out.astype(np.uint8) * 255


def opening(mask, kernel):

    return dilate(erode(mask, kernel), kernel)


def closing(mask, kernel):

    return erode(dilate(mask, kernel), kernel)


def remove_small_blobs(mask, min_area=MIN_BLOB_AREA):

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    keep = np.zeros(n, dtype=bool)

    keep[1:] = (
        stats[1:, cv2.CC_STAT_AREA] >= min_area
    )

    return keep[labels].astype(np.uint8) * 255


def clean_mask(mask, open_kernel, close_kernel):

    return remove_small_blobs(
        closing(
            opening(mask, open_kernel),
            close_kernel
        )
    )


def segment_colors(image, color_ranges=None, return_raw=False):

    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            "segment_colors expects a BGR image of shape (H, W, 3)"
        )

    color_ranges = color_ranges or COLOR_RANGES

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    open_k = make_kernel(OPEN_KERNEL_SIZE)
    close_k = make_kernel(CLOSE_KERNEL_SIZE)

    masks = {}
    raw_masks = {}

    for name, cfg in color_ranges.items():

        raw = in_range(
            hsv,
            cfg["hue"],
            cfg["s_min"],
            cfg["v_min"]
        )

        raw_masks[name] = raw

        masks[name] = clean_mask(
            raw,
            open_k,
            close_k
        )

    foreground = np.zeros(
        hsv.shape[:2],
        dtype=np.uint8
    )

    for m in masks.values():
        foreground = np.maximum(foreground, m)

    result = {
        "masks": masks,
        "foreground": foreground,
        "hsv": hsv
    }

    if return_raw:
        result["raw_masks"] = raw_masks

    return result


def find_distance_peaks(
    component,
    peak_ratio=0.38,
    peak_kernel_size=11,
    min_peak_distance=22
):
    binary = np.where(component > 0, 255, 0).astype(np.uint8)

    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    max_distance = float(distance.max())

    if max_distance <= 0:
        return distance, []

    smooth_distance = cv2.GaussianBlur(
        distance, (5, 5), 0
    )

    kernel_size = max(3, int(peak_kernel_size) | 1)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    local_maximum = cv2.dilate(smooth_distance, kernel)

    threshold = max(2.0, max_distance * float(peak_ratio))
    peak_mask = (
        (smooth_distance >= local_maximum - 1e-4) &
        (smooth_distance >= threshold) &
        (binary > 0)
    ).astype(np.uint8)

    count, peak_labels, stats, _ = cv2.connectedComponentsWithStats(
        peak_mask,
        connectivity=8
    )

    candidates = []

    for label_id in range(1, count):
        region = (peak_labels == label_id)
        if not np.any(region):
            continue

        region_values = np.where(region, smooth_distance, -1.0)
        py, px = np.unravel_index(
            int(np.argmax(region_values)),
            region_values.shape
        )

        candidates.append((
            float(distance[py, px]),
            (int(px), int(py))
        ))

    candidates.sort(key=lambda item: item[0], reverse=True)

    selected = []
    min_distance = max(5.0, float(min_peak_distance))

    for _, point in candidates:
        if all(
            np.hypot(
                point[0] - chosen[0],
                point[1] - chosen[1]
            ) >= min_distance
            for chosen in selected
        ):
            selected.append(point)

    return distance, selected


def watershed_split(component, peak_points, min_area=800):
    binary = np.where(component > 0, 255, 0).astype(np.uint8)

    if len(peak_points) < 2:
        return [binary]

    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

    markers = np.zeros(binary.shape, dtype=np.int32)
    markers[binary == 0] = 1

    for marker_id, (x, y) in enumerate(peak_points, start=2):
        if binary[y, x] == 0:
            return [binary]

        cv2.circle(
            markers,
            (int(x), int(y)),
            3,
            int(marker_id),
            thickness=-1
        )

    normalized_distance = cv2.normalize(
        distance,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    topography = 255 - normalized_distance
    watershed_image = cv2.cvtColor(
        topography,
        cv2.COLOR_GRAY2BGR
    )

    cv2.watershed(watershed_image, markers)

    minimum_piece_area = max(30, int(min_area * 0.40))

    def extract_seed_regions(label_image):
        regions = []

        for marker_id, (seed_x, seed_y) in enumerate(peak_points, start=2):
            region = (
                (label_image == marker_id) &
                (binary > 0)
            ).astype(np.uint8)

            count, labels, stats, _ = cv2.connectedComponentsWithStats(
                region,
                connectivity=8
            )

            seed_label = int(labels[seed_y, seed_x])
            if seed_label == 0:
                return None

            piece = (labels == seed_label).astype(np.uint8) * 255
            if cv2.countNonZero(piece) < minimum_piece_area:
                return None

            regions.append(piece)

        return regions

    pieces = extract_seed_regions(markers)

    if pieces is not None:
        covered = sum(cv2.countNonZero(piece) for piece in pieces)
        original_area = cv2.countNonZero(binary)

        if original_area > 0 and covered / float(original_area) >= 0.80:
            return pieces

    yy, xx = np.indices(binary.shape)

    squared_distances = np.stack([
        (xx - seed_x) ** 2 + (yy - seed_y) ** 2
        for seed_x, seed_y in peak_points
    ], axis=0)

    nearest_seed = np.argmin(squared_distances, axis=0)
    fallback_pieces = []

    for seed_index, (seed_x, seed_y) in enumerate(peak_points):
        region = (
            (nearest_seed == seed_index) &
            (binary > 0)
        ).astype(np.uint8)

        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            region,
            connectivity=8
        )

        seed_label = int(labels[seed_y, seed_x])
        if seed_label == 0:
            return [binary]

        piece = (labels == seed_label).astype(np.uint8) * 255

        if cv2.countNonZero(piece) < minimum_piece_area:
            return [binary]

        fallback_pieces.append(piece)

    if len(fallback_pieces) == len(peak_points):
        covered = sum(
            cv2.countNonZero(piece)
            for piece in fallback_pieces
        )
        original_area = cv2.countNonZero(binary)

        if original_area > 0 and covered / float(original_area) >= 0.80:
            return fallback_pieces

    return [binary]


def make_object(binary_mask, object_id):
    binary = np.where(binary_mask > 0, 255, 0).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )

    if count <= 1:
        return None

    largest_label = 1 + int(
        np.argmax(stats[1:, cv2.CC_STAT_AREA])
    )

    binary = (labels == largest_label).astype(np.uint8) * 255

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)

    area = float(cv2.countNonZero(binary))
    x, y, width, height = cv2.boundingRect(contour)

    moments = cv2.moments(binary, binaryImage=True)

    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
    else:
        cx = x + width / 2.0
        cy = y + height / 2.0

    return {
        "id": int(object_id),
        "mask": binary,
        "contour": contour,
        "area": area,
        "bbox": (
            int(x),
            int(y),
            int(width),
            int(height)
        ),
        "centroid": (
            float(cx),
            float(cy)
        )
    }


def detect_and_separate(
    mask,
    min_area=800,
    split_touching=True,
    peak_ratio=0.38,
    peak_kernel_size=11,
    min_peak_distance=22
):
    if mask is None or mask.ndim != 2:
        raise ValueError(
            "detect_and_separate expects a 2D binary mask."
        )

    if min_area < 1:
        raise ValueError("min_area must be at least 1.")

    foreground = np.where(
        mask > 0,
        255,
        0
    ).astype(np.uint8)

    component_count, component_labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            foreground,
            connectivity=8
        )
    )

    separated_masks = []

    for component_id in range(1, component_count):
        component_area = int(
            stats[component_id, cv2.CC_STAT_AREA]
        )

        if component_area < min_area:
            continue

        component = (
            component_labels == component_id
        ).astype(np.uint8) * 255

        if split_touching:

            _, peak_points = find_distance_peaks(
                component,
                peak_ratio=peak_ratio,
                peak_kernel_size=peak_kernel_size,
                min_peak_distance=min_peak_distance
            )

            if len(peak_points) >= 2:
                pieces = watershed_split(
                    component,
                    peak_points,
                    min_area=min_area
                )
            else:
                pieces = [component]
        else:
            pieces = [component]

        separated_masks.extend(pieces)

    objects = []

    for object_mask in separated_masks:
        item = make_object(
            object_mask,
            object_id=len(objects) + 1
        )

        if item is not None and item["area"] >= min_area:
            objects.append(item)

    objects.sort(
        key=lambda item: (
            item["centroid"][1],
            item["centroid"][0]
        )
    )

    labels = np.zeros(
        foreground.shape,
        dtype=np.int32
    )

    for object_id, item in enumerate(objects, start=1):
        item["id"] = object_id
        labels[item["mask"] > 0] = object_id

    visualization = cv2.cvtColor(
        foreground,
        cv2.COLOR_GRAY2BGR
    )

    for item in objects:
        x, y, width, height = item["bbox"]
        cx, cy = item["centroid"]

        cv2.drawContours(
            visualization,
            [item["contour"]],
            -1,
            (0, 255, 255),
            2
        )

        cv2.rectangle(
            visualization,
            (x, y),
            (x + width, y + height),
            (0, 255, 0),
            2
        )

        cv2.circle(
            visualization,
            (int(round(cx)), int(round(cy))),
            4,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            visualization,
            str(item["id"]),
            (x, max(20, y - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2
        )

    return {
        "objects": objects,
        "count": len(objects),
        "labels": labels,
        "foreground": foreground,
        "visualization": visualization
    }

def get_actual_counts():

    actual_counts = {}

    print("\n========== TESTING INPUT ==========")
    print("Enter the actual number of candies for each color.")

    for color in COLOR_RANGES:

        while True:
            try:
                count = int(input(f"Actual {color} candies: "))

                if count < 0:
                    print("Count cannot be negative!")
                    continue

                actual_counts[color] = count
                break

            except ValueError:
                print("Please enter a valid number!")

    return actual_counts


def evaluate_results(actual_counts, detected_counts):

    results = {}

    total_actual = sum(actual_counts.values())
    total_detected = sum(detected_counts.values())

    total_error = 0

    for color in COLOR_RANGES:

        actual = actual_counts[color]
        detected = detected_counts[color]

        error = abs(actual - detected)

        if max(actual, detected) == 0:
            accuracy = 100.0
        else:
            accuracy = (
                1 - error / max(actual, detected)
            ) * 100

        total_error += error

        results[color] = {
            "actual": actual,
            "detected": detected,
            "error": error,
            "accuracy": accuracy
        }

    if max(total_actual, total_detected) == 0:
        overall_accuracy = 100.0
    else:
        overall_accuracy = (
            1 - total_error / max(total_actual, total_detected)
        ) * 100

    return results, total_actual, total_detected, total_error, overall_accuracy

def display_evaluation(results, total_actual,
                       total_detected, total_error,
                       overall_accuracy):

    print("\n========== PERFORMANCE EVALUATION ==========")

    print(
        f"\n{'Color':<12}"
        f"{'Actual':<12}"
        f"{'Detected':<12}"
        f"{'Error':<12}"
        f"{'Accuracy':<12}"
    )

    print("-" * 60)

    for color, data in results.items():

        print(
            f"{color:<12}"
            f"{data['actual']:<12}"
            f"{data['detected']:<12}"
            f"{data['error']:<12}"
            f"{data['accuracy']:.2f}%"
        )

    print("-" * 60)

    print(f"Actual Total:       {total_actual}")
    print(f"Detected Total:     {total_detected}")
    print(f"Total Error:        {total_error}")
    print(f"Overall Accuracy:   {overall_accuracy:.2f}%")
    end_time = time.perf_counter()

    processing_time = end_time - start_time

    print(f"Processing Time: {processing_time:.4f} seconds")

    print("\n============================================")


def display_histogram(results, output_dir):

    colors = list(results.keys())

    actual_counts = [
        results[color]["actual"]
        for color in colors
    ]

    detected_counts = [
        results[color]["detected"]
        for color in colors
    ]

    x = np.arange(len(colors))
    width = 0.35

    plt.figure(figsize=(10, 6))

    plt.bar(
        x - width / 2,
        actual_counts,
        width,
        label="Actual Count",
        color="#9333EA"
    )

    plt.bar(
        x + width / 2,
        detected_counts,
        width,
        label="Detected Count",
        color="#87CEFA"
    )

    plt.xlabel("Candy Colors")
    plt.ylabel("Number of Candies")
    plt.title("Actual vs Detected M&M Candies")

    plt.xticks(x, colors)
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()

    plt.savefig(
        os.path.join(output_dir, "histogram.png")
    )

    plt.show()
    plt.close()


def save_testing_report(results, total_actual,
                        total_detected, total_error,
                        overall_accuracy, output_dir):

    report_path = os.path.join(
        output_dir,
        "testing_report.txt"
    )

    with open(report_path, "w") as report:

        report.write("M&M COLOR DETECTION - TESTING REPORT\n")
        report.write("=" * 55 + "\n\n")

        report.write(
            f"{'Color':<12}"
            f"{'Actual':<12}"
            f"{'Detected':<12}"
            f"{'Error':<12}"
            f"{'Accuracy':<12}\n"
        )

        report.write("-" * 60 + "\n")

        for color, data in results.items():

            report.write(
                f"{color:<12}"
                f"{data['actual']:<12}"
                f"{data['detected']:<12}"
                f"{data['error']:<12}"
                f"{data['accuracy']:.2f}%\n"
            )

        report.write("-" * 60 + "\n\n")

        report.write(f"Actual Total: {total_actual}\n")
        report.write(f"Detected Total: {total_detected}\n")
        report.write(f"Total Error: {total_error}\n")

        report.write(
            f"Overall Accuracy: {overall_accuracy:.2f}%\n"
        )

        report.write("\nTesting completed successfully.")

    print("\nTesting report saved at:", report_path)


def main():

    root = Tk()
    root.withdraw()

    image_path = filedialog.askopenfilename(
        title="Select an M&M Image",
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png *.bmp")
        ]
    )

    root.destroy()

    if not image_path:
        print("No image selected!")
        return

    image = cv2.imread(image_path)

    if image is None:
        print("Error: Could not read image!")
        return

    print("Image loaded successfully!")

    processed_image = preprocess_image(image)

    print("Preprocessing completed!")

    segmentation_result = segment_colors(
        processed_image,
        return_raw=True
    )

    print("Segmentation completed!")

    output_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "outputs"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    all_detections = {}

    print("\nColor       Pixels       Detected Candies")
    print("-----------------------------------------")

    for color_name, color_mask in (
        segmentation_result["masks"].items()
    ):

        detection_result = detect_and_separate(
            color_mask,
            min_area=MIN_BLOB_AREA,
            split_touching=True
        )

        all_detections[color_name] = (
            detection_result["objects"]
        )

        cv2.imwrite(
            os.path.join(
                output_dir,
                f"mask_{color_name}_clean.png"
            ),
            color_mask
        )

        cv2.imwrite(
            os.path.join(
                output_dir,
                f"mask_{color_name}_raw.png"
            ),
            segmentation_result["raw_masks"][color_name]
        )

        cv2.imwrite(
            os.path.join(
                output_dir,
                f"{color_name}_detected.png"
            ),
            detection_result["visualization"]
        )

        label_image = cv2.normalize(
            detection_result["labels"],
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        cv2.imwrite(
            os.path.join(
                output_dir,
                f"{color_name}_labels.png"
            ),
            label_image
        )

        pixel_count = int(
            np.count_nonzero(color_mask)
        )

        print(
            f"{color_name:10s} "
            f"{pixel_count:10d} "
            f"{detection_result['count']:18d}"
        )

    cv2.imwrite(
        os.path.join(
            output_dir,
            "mask_foreground.png"
        ),
        segmentation_result["foreground"]
    )

    total_count = sum(
        len(items)
        for items in all_detections.values()
    )

    detected_counts = {
        color: len(items)
        for color, items in all_detections.items()
    }

    actual_counts = get_actual_counts()

    results, total_actual, total_detected, total_error, overall_accuracy = (
        evaluate_results(
            actual_counts,
            detected_counts
        )
    )

    display_evaluation(
        results,
        total_actual,
        total_detected,
        total_error,
        overall_accuracy
    )

    display_histogram(
        results,
        output_dir
    )

    save_testing_report(
        results,
        total_actual,
        total_detected,
        total_error,
        overall_accuracy,
        output_dir
    )

    print("-----------------------------------------")

    print(
        f"{'TOTAL':10s} "
        f"{'':10s} "
        f"{total_count:18d}"
    )

    print("\nDetection completed!")

    print(
        "Results saved in:",
        output_dir
    )

    return all_detections


if __name__ == "__main__":
    main()