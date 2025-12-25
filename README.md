# Pupil-AI: Pupil Detection & Data Collection

This project provides tools for collecting pupil image data and analyzing it, primarily focused on building datasets for letter recognition/typing through eye movements.

## Project Structure

- **`get_pupil_data.py`**: A Python script using OpenCV to collect dataset images. It detects faces and eyes, extracts the pupil region, and saves cropped images labeled by character (A-Z, space, backspace).
- **`pupil-ai.ipynb`**: Jupyter notebook containing analysis, visualization, and potentially model training code for the pupil data.
- **`pupil-ai-showcase.ipynb`**: A showcase notebook demonstrating the capabilities or results of the project.
- **`models/`**: Directory containing trained models or Haar cascade files.
- **`images/`**: Directory for storing collected or sample images.

## Prerequisites

To run the code in this repository, you need Python installed with the following libraries:

*   OpenCV (`opencv-python`)
*   NumPy (`numpy`)
*   Jupyter Notebook (`notebook` or `jupyterlab`)

You can install the necessary dependencies using pip:

```bash
pip install opencv-python numpy notebook
```

## Data Collection (`get_pupil_data.py`)

This script captures video from your webcam, detects your eye, and saves cropped images of your pupil while you focus on specific letters.

### Usage

1.  **Configure Camera**: By default, the script uses camera index `0`. If you have multiple cameras or it fails to open, try changing `cv2.VideoCapture(0, ...)` to `cv2.VideoCapture(1, ...)` in the script.
2.  **Run the Script**:
    ```bash
    python get_pupil_data.py
    ```
3.  **Follow Instructions**:
    *   The script will display a window showing the camera feed.
    *   It will prompt you to "Think of: [Letter]".
    *   Look at the screen/camera and focus as if you are typing that letter.
    *   The script automatically crops and saves pupil images to `E:\Pupil-AI\pupil_dataset_english_alphabet` (configurable in the script).
    *   Press `q` to quit early if needed.

## Analysis

Open `pupil-ai.ipynb` to explore the collected data and run analysis:

```bash
jupyter notebook pupil-ai.ipynb
```

## Troubleshooting

- **"Could not load Haar cascade files"**: Ensure OpenCV is installed correctly. The script uses standard cascades included with `cv2.data.haarcascades`.
- **"Cannot open camera"**: Check if another application (Zoom, Teams, etc.) is using the camera.

## License

[Add License Information Here]
