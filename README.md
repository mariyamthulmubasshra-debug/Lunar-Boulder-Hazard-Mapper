# 🌕 Lunar Boulder Hazard Mapper

### AI-Based Boulder Detection and Relative Hazard Mapping on the Lunar Surface

Exploring the Moon and identifying suitable landing areas is an important part of future space missions. One challenge is the presence of rocks and boulders on the lunar surface, which can create risks during spacecraft landing.

**Lunar Boulder Hazard Mapper** is a project that uses computer vision to detect boulder-like objects in lunar surface images and compare different regions based on their detected boulder count and segmented area.

The main idea is to make it easier to identify regions with fewer detected boulders and provide a simple visual comparison of potential landing areas.

## 🚀 Features

- **Boulder Detection:** Uses a trained YOLO11n-seg model to identify boulder candidates in uploaded lunar images.
- **Segmentation Masks:** Highlights detected objects using segmentation masks.
- **Relative Hazard Mapping:** Divides the image into a 3×3 grid and compares the regions based on detected boulder count and segmented area.
- **Visual Comparison:** Displays regions using green, yellow, and red colours according to their relative scores.
- **Adjustable Confidence:** Allows users to change the confidence threshold for detection.
- **Lunar Knowledge Assistant:** Provides answers to basic lunar science and project-related questions using a curated knowledge base, with Gemini API support when available.
- **Fallback Support:** Uses the local knowledge base when the Gemini service is unavailable.

## 🛠️ How It Works

1. Upload a lunar surface image in JPG, JPEG, or PNG format.
2. The trained YOLO11n-seg model processes the image and detects boulder candidates.
3. Segmentation masks are applied to highlight the detected objects.
4. The image is divided into nine equal regions using a 3×3 grid.
5. Each region is analysed based on its detected boulder count and segmented area.
6. A relative score is calculated for each region.
7. The results are displayed as a colour-coded map for easy comparison.

## 📊 Relative Scoring Method

The project uses two factors to compare the nine regions:

- Number of detected boulder candidates.
- Total segmented area occupied by the detected candidates.

Both factors are normalized and given equal importance.

**Relative Score = (0.5 × Normalized Boulder Count) + (0.5 × Normalized Segmented Area)**

The colours represent the relative scores within the uploaded image:

- 🟢 **Green:** Region with the lowest relative score.
- 🟡 **Yellow:** Region with an intermediate relative score.
- 🔴 **Red:** Region with the highest relative score.

These colours are only used to compare regions. They should not be interpreted as certified safe, caution, or unsafe landing classifications.

## 🧠 Model Training

The object detection and segmentation model was trained using the **YOLO11n-seg** architecture on the lunar subset of the BOULDERING dataset.

| Parameter | Details |
|---|---|
| Model | YOLO11n-seg |
| Dataset | BOULDERING Lunar Subset |
| Training Epochs | 27 |
| Image Size | 640 × 640 |
| Batch Size | 8 |
| Training Platform | Google Colab |
| GPU | NVIDIA Tesla T4 |
| Best Checkpoint | Epoch 19 |
| Model Size | Approximately 5.75 MB |

## 📈 Model Evaluation

The trained model was evaluated on an independent test dataset containing 260 images and 7,162 annotated boulder instances.

| Metric | Bounding Box | Segmentation Mask |
|---|---:|---:|
| Precision | 0.666 | 0.404 |
| Recall | 0.600 | 0.376 |
| mAP50 | 0.654 | 0.293 |
| mAP50-95 | 0.257 | 0.073 |

**Inference time:** Approximately 7.2 ms per image for model inference on an NVIDIA Tesla T4 GPU. This does not represent the total application processing time.

## 🌙 Lunar Knowledge Assistant

The application also includes a small knowledge assistant to help users understand lunar science and the project.

It uses information from curated knowledge files and can connect to the Gemini API to generate answers. If the API is unavailable, it can still provide responses using the local knowledge base.

The assistant also provides relevant NASA references where available.

## 💻 Technologies Used

- Python
- YOLO11n-seg
- PyTorch
- Streamlit
- OpenCV
- NumPy
- Pillow
- Google Gemini API
- Google Colab

## ⚙️ Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/mariyamthulmubasshra-debug/Lunar-Boulder-Hazard-Mapper.git
```

### 2. Open the project folder

```bash
cd Lunar-Boulder-Hazard-Mapper
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

For Windows:

```bash
.venv\Scripts\activate
```

### 5. Install the required packages

```bash
python -m pip install -r requirements.txt
```

### 6. Run the application

```bash
python -m streamlit run src/app.py
```

The application will open in your browser.

## 📁 Project Structure

```text
Lunar-Boulder-Hazard-Mapper/
│
├── configs/
│   └── model_config.yaml
│
├── knowledge/
│   ├── lunar_hazard_notes.txt
│   └── project_results.txt
│
├── models/
│   └── best.pt
│
├── results/
│   ├── test_evaluation_plots/
│   └── baseline_results.txt
│
├── src/
│   ├── app.py
│   └── rag_assistant.py
│
├── .gitignore
├── packages.txt
├── requirements.txt
├── runtime.txt
└── README.md
```

## ⚠️ Current Limitations

This project is an initial step towards image-based lunar boulder analysis. It has some limitations:

- The model identifies boulder candidates and does not confirm every detection as an actual boulder.
- The hazard scores are relative comparisons between regions in the same image.
- The application does not currently calculate actual boulder dimensions or distances in metres.
- It does not use georeferenced lunar coordinates.
- Factors such as surface slope, terrain roughness, lighting conditions, and spacecraft landing constraints are not included.
- The output should not be treated as a complete or certified lunar landing safety assessment.

## 🔭 Future Improvements

There is still room to improve the project. Some possible directions include:

- Improving boulder detection and segmentation accuracy.
- Adding lunar terrain slope and roughness analysis.
- Integrating geospatial information when suitable image metadata is available.
- Exploring more detailed landing-site assessment methods.
- Expanding the lunar science knowledge base.

## 📚 References

- [NASA](https://www.nasa.gov/)
- [NASA Planetary Data System](https://pds.nasa.gov/)
- [BOULDERING Dataset](https://bouldering-dataset.github.io/)
- [Ultralytics Documentation](https://docs.ultralytics.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

**Lunar Boulder Hazard Mapper** is a learning and development project focused on applying computer vision to lunar surface analysis. It brings together object detection, segmentation, and simple visual comparisons to explore one of the challenges involved in lunar landing-site assessment.
