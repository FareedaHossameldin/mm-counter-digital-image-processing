import cv2
import numpy as np
import os
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

BG = "#171033"
SIDEBAR = "#1E1440"
CARD = "#2D1950"
CARD2 = "#38205E"
PURPLE = "#9333EA"
LIGHT_PURPLE = "#A855F7"
LAVENDER = "#C4B5FD"
LIGHT_BLUE = "#87CEFA"
WHITE = "#F5F3FF"
GRAY = "#A69BBE"
GREEN = "#34D399"

COLOR_RANGES = {
    "red": {"hue": [(0, 8), (165, 179)], "s_min": 90, "v_min": 70},
    "orange": {"hue": [(9, 19)], "s_min": 110, "v_min": 100},
    "yellow": {"hue": [(20, 36)], "s_min": 90, "v_min": 100},
    "green": {"hue": [(37, 85)], "s_min": 70, "v_min": 60},
    "blue": {"hue": [(86, 125)], "s_min": 90, "v_min": 60}
}

MIN_BLOB_AREA = 800
OPEN_KERNEL_SIZE = 11
CLOSE_KERNEL_SIZE = 7


def preprocess_image(image):
    if image is None:
        raise ValueError("Image not found!")
    return cv2.GaussianBlur(image, (5, 5), 0)


def in_range(hsv, hue_ranges, s_min, v_min):
    h, s, v = cv2.split(hsv)
    hue_mask = np.zeros(h.shape, dtype=np.uint8)

    for low, high in hue_ranges:
        hue_mask |= cv2.inRange(h, low, high)

    saturation_mask = cv2.inRange(s, s_min, 255)
    value_mask = cv2.inRange(v, v_min, 255)

    return cv2.bitwise_and(
        hue_mask,
        cv2.bitwise_and(saturation_mask, value_mask)
    )


def segment_colors(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (OPEN_KERNEL_SIZE, OPEN_KERNEL_SIZE)
    )

    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (CLOSE_KERNEL_SIZE, CLOSE_KERNEL_SIZE)
    )

    masks = {}
    raw_masks = {}

    for name, cfg in COLOR_RANGES.items():
        raw = in_range(
            hsv,
            cfg["hue"],
            cfg["s_min"],
            cfg["v_min"]
        )

        opened = cv2.morphologyEx(
            raw, cv2.MORPH_OPEN, open_kernel
        )

        cleaned = cv2.morphologyEx(
            opened, cv2.MORPH_CLOSE, close_kernel
        )

        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            cleaned, 8
        )

        final_mask = np.zeros_like(cleaned)

        for i in range(1, count):
            if stats[i, cv2.CC_STAT_AREA] >= MIN_BLOB_AREA:
                final_mask[labels == i] = 255

        masks[name] = final_mask
        raw_masks[name] = raw

    foreground = np.zeros(hsv.shape[:2], dtype=np.uint8)

    for mask in masks.values():
        foreground = np.maximum(foreground, mask)

    return {
        "masks": masks,
        "raw_masks": raw_masks,
        "foreground": foreground
    }


def find_distance_peaks(component):
    binary = np.where(component > 0, 255, 0).astype(np.uint8)

    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

    if distance.max() <= 0:
        return []

    smooth = cv2.GaussianBlur(distance, (5, 5), 0)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (11, 11)
    )

    local_max = cv2.dilate(smooth, kernel)

    peak_mask = (
        (smooth >= local_max - 1e-4) &
        (smooth >= max(2.0, distance.max() * 0.38)) &
        (binary > 0)
    ).astype(np.uint8)

    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        peak_mask, 8
    )

    candidates = []

    for i in range(1, count):
        region = labels == i
        values = np.where(region, smooth, -1)
        y, x = np.unravel_index(np.argmax(values), values.shape)
        candidates.append((distance[y, x], (int(x), int(y))))

    candidates.sort(reverse=True, key=lambda item: item[0])

    selected = []

    for _, point in candidates:
        if all(
            np.hypot(
                point[0] - p[0],
                point[1] - p[1]
            ) >= 22
            for p in selected
        ):
            selected.append(point)

    return selected


def watershed_split(component, points):
    binary = np.where(component > 0, 255, 0).astype(np.uint8)

    if len(points) < 2:
        return [binary]

    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

    markers = np.zeros(binary.shape, dtype=np.int32)
    markers[binary == 0] = 1

    for marker_id, (x, y) in enumerate(points, start=2):
        cv2.circle(markers, (x, y), 3, marker_id, -1)

    normalized = cv2.normalize(
        distance, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    topography = 255 - normalized
    watershed_image = cv2.cvtColor(
        topography, cv2.COLOR_GRAY2BGR
    )

    cv2.watershed(watershed_image, markers)

    pieces = []

    for marker_id in range(2, len(points) + 2):
        piece = (
            (markers == marker_id) & (binary > 0)
        ).astype(np.uint8) * 255

        if cv2.countNonZero(piece) >= MIN_BLOB_AREA * 0.4:
            pieces.append(piece)

    if len(pieces) == len(points):
        return pieces

    return [binary]


def detect_objects(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    objects = []

    for component_id in range(1, count):
        area = stats[component_id, cv2.CC_STAT_AREA]

        if area < MIN_BLOB_AREA:
            continue

        component = (
            labels == component_id
        ).astype(np.uint8) * 255

        points = find_distance_peaks(component)

        if len(points) >= 2:
            pieces = watershed_split(component, points)
        else:
            pieces = [component]

        for piece in pieces:
            if cv2.countNonZero(piece) < MIN_BLOB_AREA:
                continue

            contours, _ = cv2.findContours(
                piece,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            if not contours:
                continue

            contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(contour)

            moments = cv2.moments(piece, binaryImage=True)

            if moments["m00"] == 0:
                continue

            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])

            objects.append({
                "contour": contour,
                "bbox": (x, y, w, h),
                "centroid": (cx, cy),
                "mask": piece,
                "area": cv2.countNonZero(piece)
            })

    objects.sort(
        key=lambda item: (
            item["centroid"][1],
            item["centroid"][0]
        )
    )

    return objects


def evaluate_results(actual, detected):
    results = {}
    total_error = 0

    for color in COLOR_RANGES:
        a = actual[color]
        d = detected[color]
        error = abs(a - d)

        accuracy = (
            100.0 if max(a, d) == 0
            else (1 - error / max(a, d)) * 100
        )

        results[color] = {
            "actual": a,
            "detected": d,
            "error": error,
            "accuracy": accuracy
        }

        total_error += error

    total_actual = sum(actual.values())
    total_detected = sum(detected.values())

    overall_accuracy = (
        100.0 if max(total_actual, total_detected) == 0
        else (
            1 - total_error / max(total_actual, total_detected)
        ) * 100
    )

    return (
        results,
        total_actual,
        total_detected,
        total_error,
        overall_accuracy
    )


class MMDashboard:

    def __init__(self, root):
        self.root = root
        self.root.title("M&M Color Detection System")
        self.root.geometry("1250x820")
        self.root.minsize(1050, 700)
        self.root.configure(bg=BG)

        self.image_path = None
        self.original_image = None
        self.processed_image = None
        self.detected_counts = {}
        self.detection_objects = {}
        self.results = None
        self.output_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "outputs"
        )

        os.makedirs(self.output_dir, exist_ok=True)

        self.actual_entries = {}

        self.build_interface()

    def build_interface(self):
        self.sidebar = tk.Frame(
            self.root, bg=SIDEBAR, width=225
        )
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        tk.Label(
            self.sidebar,
            text="M&M VISION",
            bg=SIDEBAR,
            fg=WHITE,
            font=("Segoe UI", 20, "bold")
        ).pack(pady=(35, 5))

        tk.Label(
            self.sidebar,
            text="COLOR DETECTION SYSTEM",
            bg=SIDEBAR,
            fg=LAVENDER,
            font=("Segoe UI", 8, "bold")
        ).pack(pady=(0, 45))

        self.sidebar_button("Upload Image", self.upload_image, "image-plus")
        self.sidebar_button("Run Detection", self.run_detection, "scan")
        self.sidebar_button("Save Results", self.save_results, "save")
        self.sidebar_button("Show Histogram", self.show_histogram, "chart")

        tk.Frame(
            self.sidebar, bg=SIDEBAR
        ).pack(expand=True)

        tk.Label(
            self.sidebar,
            text="M&M Detection Project\nComputer Vision",
            bg=SIDEBAR,
            fg=GRAY,
            font=("Segoe UI", 9),
            justify="center"
        ).pack(pady=25)

        main = tk.Frame(self.root, bg=BG)
        main.pack(side="left", fill="both", expand=True, padx=25, pady=20)

        header = tk.Frame(main, bg=BG)
        header.pack(fill="x", pady=(0, 20))

        tk.Label(
            header,
            text="Color Detection Dashboard",
            bg=BG,
            fg=WHITE,
            font=("Segoe UI", 23, "bold")
        ).pack(side="left")

        self.status = tk.Label(
            header,
            text="● Waiting for image",
            bg=BG,
            fg=LAVENDER,
            font=("Segoe UI", 10)
        )
        self.status.pack(side="right", pady=10)

        self.stats_frame = tk.Frame(main, bg=BG)
        self.stats_frame.pack(fill="x", pady=(0, 20))

        self.stat_values = {}

        stat_data = [
            ("Total Detected", "0"),
            ("Actual Candies", "0"),
            ("Total Error", "0"),
            ("Accuracy", "0%")
        ]

        for title, value in stat_data:
            card = tk.Frame(
                self.stats_frame,
                bg=CARD,
                padx=18,
                pady=16
            )
            card.pack(
                side="left",
                fill="both",
                expand=True,
                padx=(0, 10)
            )

            tk.Label(
                card,
                text=title,
                bg=CARD,
                fg=GRAY,
                font=("Segoe UI", 10)
            ).pack(anchor="w")

            number = tk.Label(
                card,
                text=value,
                bg=CARD,
                fg=WHITE,
                font=("Segoe UI", 22, "bold")
            )
            number.pack(anchor="w", pady=(8, 0))

            self.stat_values[title] = number

        content = tk.Frame(main, bg=BG)
        content.pack(fill="both", expand=True)

        left = tk.Frame(content, bg=BG)
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))

        right = tk.Frame(content, bg=BG, width=340)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        preview_card = tk.Frame(left, bg=CARD, padx=15, pady=15)
        preview_card.pack(fill="both", expand=True)

        tk.Label(
            preview_card,
            text="IMAGE PREVIEW",
            bg=CARD,
            fg=LAVENDER,
            font=("Segoe UI", 12, "bold")
        ).pack(anchor="w", pady=(0, 12))

        self.preview = tk.Label(
            preview_card,
            text="Upload an M&M image to get started",
            bg=CARD2,
            fg=GRAY,
            font=("Segoe UI", 12)
        )
        self.preview.pack(fill="both", expand=True)

        input_card = tk.Frame(right, bg=CARD, padx=15, pady=15)
        input_card.pack(fill="x", pady=(0, 12))

        tk.Label(
            input_card,
            text="ACTUAL CANDY COUNTS",
            bg=CARD,
            fg=LAVENDER,
            font=("Segoe UI", 12, "bold")
        ).pack(anchor="w", pady=(0, 12))

        for color in COLOR_RANGES:
            line = tk.Frame(input_card, bg=CARD)
            line.pack(fill="x", pady=5)

            tk.Label(
                line,
                text=color.capitalize(),
                bg=CARD,
                fg=WHITE,
                width=10,
                anchor="w",
                font=("Segoe UI", 10)
            ).pack(side="left")

            entry = tk.Entry(
                line,
                bg=CARD2,
                fg=WHITE,
                insertbackground=WHITE,
                relief="flat",
                justify="center",
                font=("Segoe UI", 11),
                width=10
            )
            entry.insert(0, "0")
            entry.pack(side="right", ipady=5)

            self.actual_entries[color] = entry

        tk.Button(
            input_card,
            text="RUN DETECTION",
            command=self.run_detection,
            bg=PURPLE,
            fg=WHITE,
            activebackground=LIGHT_PURPLE,
            activeforeground=WHITE,
            relief="flat",
            cursor="hand2",
            font=("Segoe UI", 11, "bold"),
            pady=11
        ).pack(fill="x", pady=(18, 0))

        results_card = tk.Frame(right, bg=CARD, padx=15, pady=15)
        results_card.pack(fill="both", expand=True)

        tk.Label(
            results_card,
            text="DETECTION RESULTS",
            bg=CARD,
            fg=LAVENDER,
            font=("Segoe UI", 12, "bold")
        ).pack(anchor="w", pady=(0, 10))

        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Treeview",
            background=CARD2,
            foreground=WHITE,
            fieldbackground=CARD2,
            rowheight=29,
            borderwidth=0,
            font=("Segoe UI", 9)
        )
        style.configure(
            "Treeview.Heading",
            background=PURPLE,
            foreground=WHITE,
            font=("Segoe UI", 9, "bold")
        )
        style.map(
            "Treeview",
            background=[("selected", LIGHT_PURPLE)]
        )

        self.table = ttk.Treeview(
            results_card,
            columns=("actual", "detected", "error"),
            show="headings",
            height=7
        )

        self.table.heading("actual", text="Actual")
        self.table.heading("detected", text="Detected")
        self.table.heading("error", text="Error")

        self.table.column("actual", width=75, anchor="center")
        self.table.column("detected", width=75, anchor="center")
        self.table.column("error", width=65, anchor="center")

        self.table.pack(fill="x")

        self.accuracy_label = tk.Label(
            results_card,
            text="Accuracy: Waiting for detection",
            bg=CARD,
            fg=GREEN,
            font=("Segoe UI", 11, "bold")
        )
        self.accuracy_label.pack(anchor="w", pady=(15, 5))

        self.time_label = tk.Label(
            results_card,
            text="Processing Time: --",
            bg=CARD,
            fg=GRAY,
            font=("Segoe UI", 9)
        )
        self.time_label.pack(anchor="w")

        self.bottom_status = tk.Label(
            main,
            text="Ready to analyze your M&M image.",
            bg=BG,
            fg=GRAY,
            font=("Segoe UI", 9)
        )
        self.bottom_status.pack(anchor="w", pady=(12, 0))

    def sidebar_button(self, text, command, icon_name):
        button = tk.Button(
            self.sidebar,
            text="   " + text,
            command=command,
            bg=SIDEBAR,
            fg=WHITE,
            activebackground=CARD2,
            activeforeground=WHITE,
            relief="flat",
            anchor="w",
            cursor="hand2",
            font=("Segoe UI", 11),
            padx=20,
            pady=14
        )
        button.pack(fill="x", padx=10, pady=3)

    def upload_image(self):
        path = filedialog.askopenfilename(
            title="Select an M&M Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp")
            ]
        )

        if not path:
            return

        image = cv2.imread(path)

        if image is None:
            messagebox.showerror(
                "Error", "Could not read the selected image."
            )
            return

        self.image_path = path
        self.original_image = image
        self.processed_image = None
        self.results = None

        self.show_image(image)

        self.status.config(
            text="● Image uploaded",
            fg=GREEN
        )
        self.bottom_status.config(
            text="Image loaded successfully. Enter actual counts and run detection."
        )

        self.clear_results()

    def show_image(self, image):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        pil_image = Image.fromarray(rgb)
        pil_image.thumbnail((700, 480))

        self.photo = ImageTk.PhotoImage(pil_image)

        self.preview.config(
            image=self.photo,
            text=""
        )

    def clear_results(self):
        for item in self.table.get_children():
            self.table.delete(item)

        self.stat_values["Total Detected"].config(text="0")
        self.stat_values["Actual Candies"].config(text="0")
        self.stat_values["Total Error"].config(text="0")
        self.stat_values["Accuracy"].config(text="0%")

        self.accuracy_label.config(
            text="Accuracy: Waiting for detection"
        )
        self.time_label.config(
            text="Processing Time: --"
        )

    def get_actual_counts(self):
        actual = {}

        for color, entry in self.actual_entries.items():
            value = entry.get().strip()

            try:
                count = int(value)

                if count < 0:
                    raise ValueError

                actual[color] = count

            except ValueError:
                messagebox.showerror(
                    "Invalid Input",
                    f"Enter a valid non-negative integer for {color}."
                )
                entry.focus_set()
                return None

        return actual

    def run_detection(self):
        if self.original_image is None:
            messagebox.showwarning(
                "No Image",
                "Please upload an image first."
            )
            return

        actual = self.get_actual_counts()

        if actual is None:
            return

        try:
            self.status.config(
                text="● Processing image...",
                fg=LAVENDER
            )
            self.root.update_idletasks()

            start_time = time.perf_counter()

            processed = preprocess_image(self.original_image)

            segmentation = segment_colors(processed)

            all_detections = {}
            detected_counts = {}

            for color, mask in segmentation["masks"].items():
                objects = detect_objects(mask)

                all_detections[color] = objects
                detected_counts[color] = len(objects)

                cv2.imwrite(
                    os.path.join(
                        self.output_dir,
                        f"mask_{color}_clean.png"
                    ),
                    mask
                )

                cv2.imwrite(
                    os.path.join(
                        self.output_dir,
                        f"mask_{color}_raw.png"
                    ),
                    segmentation["raw_masks"][color]
                )

                visualization = cv2.cvtColor(
                    mask,
                    cv2.COLOR_GRAY2BGR
                )

                for i, item in enumerate(objects, start=1):
                    x, y, w, h = item["bbox"]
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
                        (x + w, y + h),
                        (0, 255, 0),
                        2
                    )

                    cv2.circle(
                        visualization,
                        (cx, cy),
                        4,
                        (0, 0, 255),
                        -1
                    )

                    cv2.putText(
                        visualization,
                        str(i),
                        (x, max(20, y - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 0, 0),
                        2
                    )

                cv2.imwrite(
                    os.path.join(
                        self.output_dir,
                        f"{color}_detected.png"
                    ),
                    visualization
                )

            cv2.imwrite(
                os.path.join(
                    self.output_dir,
                    "mask_foreground.png"
                ),
                segmentation["foreground"]
            )

            processing_time = time.perf_counter() - start_time

            self.detected_counts = detected_counts
            self.detection_objects = all_detections

            (
                self.results,
                total_actual,
                total_detected,
                total_error,
                overall_accuracy
            ) = evaluate_results(actual, detected_counts)

            self.update_results(
                total_actual,
                total_detected,
                total_error,
                overall_accuracy,
                processing_time
            )

            self.show_detection_preview()

            self.status.config(
                text="● Detection completed",
                fg=GREEN
            )

            self.bottom_status.config(
                text=f"Detection completed successfully. Results saved in: {self.output_dir}"
            )

        except Exception as error:
            messagebox.showerror(
                "Detection Error",
                str(error)
            )

            self.status.config(
                text="● Detection failed",
                fg="#F87171"
            )

    def show_detection_preview(self):
        if self.original_image is None:
            return

        preview = self.original_image.copy()

        for objects in self.detection_objects.values():
            for i, item in enumerate(objects, start=1):
                x, y, w, h = item["bbox"]
                cx, cy = item["centroid"]

                cv2.drawContours(
                    preview,
                    [item["contour"]],
                    -1,
                    (255, 255, 0),
                    2
                )

                cv2.rectangle(
                    preview,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    preview,
                    str(i),
                    (x, max(20, y - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 0),
                    2
                )

        self.show_image(preview)

    def update_results(
        self,
        total_actual,
        total_detected,
        total_error,
        accuracy,
        processing_time
    ):
        for item in self.table.get_children():
            self.table.delete(item)

        for color, data in self.results.items():
            self.table.insert(
                "",
                "end",
                values=(
                    data["actual"],
                    data["detected"],
                    data["error"]
                ),
                text=color
            )

        self.stat_values["Total Detected"].config(
            text=str(total_detected)
        )

        self.stat_values["Actual Candies"].config(
            text=str(total_actual)
        )

        self.stat_values["Total Error"].config(
            text=str(total_error)
        )

        self.stat_values["Accuracy"].config(
            text=f"{accuracy:.2f}%"
        )

        self.accuracy_label.config(
            text=f"Overall Accuracy: {accuracy:.2f}%"
        )

        self.time_label.config(
            text=f"Processing Time: {processing_time:.4f} seconds"
        )

    def show_histogram(self):
        if self.results is None:
            messagebox.showwarning(
                "No Results",
                "Run detection before viewing the histogram."
            )
            return

        colors = list(self.results.keys())

        actual = [
            self.results[c]["actual"] for c in colors
        ]

        detected = [
            self.results[c]["detected"] for c in colors
        ]

        window = tk.Toplevel(self.root)
        window.title("M&M Detection Histogram")
        window.geometry("750x520")
        window.configure(bg=BG)

        tk.Label(
            window,
            text="ACTUAL VS DETECTED CANDIES",
            bg=BG,
            fg=WHITE,
            font=("Segoe UI", 17, "bold")
        ).pack(pady=15)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        fig.patch.set_facecolor(BG)
        ax.set_facecolor(CARD)

        x = np.arange(len(colors))
        width = 0.35

        ax.bar(
            x - width / 2,
            actual,
            width,
            label="Actual Count",
            color="#9333EA"
        )

        ax.bar(
            x + width / 2,
            detected,
            width,
            label="Detected Count",
            color="#87CEFA"
        )

        ax.set_xticks(x)
        ax.set_xticklabels(colors, color=WHITE)
        ax.set_ylabel("Number of Candies", color=WHITE)
        ax.set_xlabel("Candy Colors", color=WHITE)
        ax.tick_params(colors=WHITE)

        ax.set_title(
            "Actual vs Detected M&M Candies",
            color=WHITE
        )

        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        for spine in ax.spines.values():
            spine.set_color(GRAY)

        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=window)
        canvas.draw()
        canvas.get_tk_widget().pack(
            fill="both",
            expand=True,
            padx=15,
            pady=10
        )

        window.protocol(
            "WM_DELETE_WINDOW",
            lambda: (plt.close(fig), window.destroy())
        )

    def save_results(self):
        if self.results is None:
            messagebox.showwarning(
                "No Results",
                "Run detection before saving results."
            )
            return

        report_path = os.path.join(
            self.output_dir,
            "testing_report.txt"
        )

        total_actual = sum(
            d["actual"] for d in self.results.values()
        )

        total_detected = sum(
            d["detected"] for d in self.results.values()
        )

        total_error = sum(
            d["error"] for d in self.results.values()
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

            for color, data in self.results.items():
                report.write(
                    f"{color:<12}"
                    f"{data['actual']:<12}"
                    f"{data['detected']:<12}"
                    f"{data['error']:<12}"
                    f"{data['accuracy']:.2f}%\n"
                )

            report.write("\n")
            report.write(f"Actual Total: {total_actual}\n")
            report.write(f"Detected Total: {total_detected}\n")
            report.write(f"Total Error: {total_error}\n")

            overall = (
                100.0 if max(total_actual, total_detected) == 0
                else (
                    1 - total_error / max(total_actual, total_detected)
                ) * 100
            )

            report.write(
                f"Overall Accuracy: {overall:.2f}%\n"
            )

            report.write("\nTesting completed successfully.")

        colors = list(self.results.keys())

        actual = [
            self.results[c]["actual"] for c in colors
        ]

        detected = [
            self.results[c]["detected"] for c in colors
        ]

        x = np.arange(len(colors))
        width = 0.35

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.bar(
            x - width / 2,
            actual,
            width,
            label="Actual Count",
            color="#9333EA"
        )

        ax.bar(
            x + width / 2,
            detected,
            width,
            label="Detected Count",
            color="#87CEFA"
        )

        ax.set_xlabel("Candy Colors")
        ax.set_ylabel("Number of Candies")
        ax.set_title("Actual vs Detected M&M Candies")
        ax.set_xticks(x)
        ax.set_xticklabels(colors)
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        fig.tight_layout()

        fig.savefig(
            os.path.join(self.output_dir, "histogram.png")
        )

        plt.close(fig)

        messagebox.showinfo(
            "Saved Successfully",
            f"Testing report and histogram saved in:\n{self.output_dir}"
        )


if __name__ == "__main__":
    root = tk.Tk()
    app = MMDashboard(root)
    root.mainloop()
