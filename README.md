# Software Behavior Prediction Using Machine Learning

Batch 5 Internship project — an AI web application that predicts the **next workflow activity** from a sequence of previous help-desk activities using a trained **LSTM** deep learning model.

## Project Description

This application loads a pre-trained LSTM model built on the **Help Desk Event Log Dataset** (Italian company). Users build a sequence of prior activities (for example: *Assign seriousness* → *Take in charge ticket* → *Wait*), and the model predicts the most likely next activity along with a confidence score.

The model artifacts are loaded **once at Flask startup** and are not retrained by this application.

## Project Structure

```text
Software-Behavior-Prediction/
├── app.py
├── generate_plots.py      # regenerates charts from dataset + model
├── dataset_stats.pkl
├── lstm_model.keras
├── encoder.pkl
├── max_length.pkl
├── requirements.txt
├── README.md
├── templates/
│   ├── base.html
│   ├── index.html         # Home
│   ├── predict.html
│   ├── about.html
│   ├── results.html
│   └── model.html
└── static/
    ├── style.css
    ├── script.js
    └── images/
        ├── confusion_matrix.png
        ├── accuracy_graph.png
        ├── loss_graph.png
        ├── activity_distribution.png
        └── screenshot_*.png
```

## Pages

| Route | Page |
|-------|------|
| `/` | Home |
| `/predict` | Predict |
| `/about` | About + dataset information |
| `/results` | Results (accuracy, loss, confusion matrix) |
| `/model` | Model Information |

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict` | Next-activity prediction JSON |
| GET | `/api/activities` | Activity vocabulary |

## Installation

Use **Python 3.9–3.12** (TensorFlow does not support Python 3.14 yet).

```bash
# Recommended on Windows if multiple Pythons are installed:
py -3.12 -m pip install -r requirements.txt
```

Or:

```bash
pip install -r requirements.txt
```

> TensorFlow may take a few minutes on first import/load.

## Run

```bash
py -3.12 app.py
```

Or:

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## How Prediction Works

1. Select previous activities from the dropdown (names come from `encoder.classes_`, not hardcoding).
2. Add them to a sequence in chronological order.
3. Click **Predict**.
4. The backend encodes the sequence, pads it to `max_length`, runs the LSTM, and returns:
   - Predicted activity name
   - Confidence percentage

### API

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict` | Next-activity prediction JSON |
| GET | `/api/activities` | Activity vocabulary |

**Example request**

```json
{
  "activities": ["Assign seriousness", "Take in charge ticket", "Wait"]
}
```

**Example response**

```json
{
  "success": true,
  "prediction": "Resolve ticket",
  "confidence": 84.28,
  "sequence_length": 3,
  "input_sequence": ["Assign seriousness", "Take in charge ticket", "Wait"]
}
```

## Model Information

| Item              | Value                          |
|-------------------|--------------------------------|
| Algorithm         | LSTM                           |
| Dataset           | Help Desk Event Log Dataset    |
| Test Accuracy     | ~80.05% (hold-out evaluation)  |
| Framework         | TensorFlow / Keras             |
| Prediction Type   | Next Activity Prediction       |

## Features

- Multi-activity sequence builder (matches LSTM training style)
- Animated confidence progress bar
- Session prediction history
- Reset / clear controls
- Loading spinner and toast notifications
- Responsive professional SaaS-style dashboard

## Important

- Do **not** retrain the model from this app.
- Keep `lstm_model.keras`, `encoder.pkl`, and `max_length.pkl` in the project root.
- Activity labels are always read from the encoder at runtime.
