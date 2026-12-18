# M&M Counter

A Digital Image Processing course project that detects, separates, classifies, and counts colored M&M candies in images using Python and OpenCV.

## Project overview

The project processes an image of colored candies and reports the number of detected pieces in each configured color category. It also attempts to separate touching candies using distance-transform peaks and watershed-based segmentation.

## Implementations

- `src/mm_counter_gui.py` — graphical user interface version.
- `src/mm_counter_cli.py` — non-GUI version that selects an image and collects manual counts through the terminal.

## Image-processing methods

The implementations use methods including:

- Gaussian blur preprocessing.
- HSV color thresholding for red, orange, yellow, green, and blue.
- Morphological opening and closing.
- Connected-component analysis.
- Distance transform and peak detection.
- Watershed segmentation for separating touching objects.
- Contour, bounding-box, and centroid extraction.
- Per-color counting and comparison with manually entered counts.

## Requirements

- Python 3
- OpenCV
- NumPy
- Matplotlib
- Pillow (for the GUI version)

Tkinter is used by the applications and is included with many Python installations. Some Linux installations require a separate Tkinter package.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the GUI version

From the repository root:

```bash
python src/mm_counter_gui.py
```

## Run the non-GUI version

```bash
python src/mm_counter_cli.py
```

The non-GUI version opens an image-selection dialog. It then asks for the manually counted number of candies in each color category.

## Repository contents

```text
M&M-Counter/
├── src/
│   ├── mm_counter_gui.py
│   └── mm_counter_cli.py
├── sample_images/
│   ├── Mm.jpeg
│   ├── Mm2.jpeg
│   └── Mm3.jpeg
├── docs/
│   ├── project_report.docx
│   └── project_presentation.pptx
├── results/
│   └── example_outputs/
├── README.md
├── requirements.txt
└── .gitignore
```

## Results and evaluation

The non-GUI implementation reports actual counts, detected counts, absolute count errors, accuracy, and processing time. It also saves detection masks, visualizations, a histogram, and a text testing report.

The files under `results/example_outputs/` are included as example outputs from the supplied project archive. They should not be treated as a guarantee of performance on other images.

## Notes

- Color thresholds and minimum object area may need adjustment for different lighting, backgrounds, and image sizes.
- Glare, shadows, and touching candies can affect detection.
- The project uses classical image-processing techniques. It does not require machine learning or deep learning models.
