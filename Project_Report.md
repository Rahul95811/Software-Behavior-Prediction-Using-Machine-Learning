# Software Behavior Prediction Using Machine Learning

**Batch 5 Internship Project**  
**Domain:** Predictive Modeling · Deep Learning · Process Mining  
**Tech Stack:** Python, Flask, TensorFlow / Keras, HTML, CSS, JavaScript  

---

## Abstract

Software support systems generate long streams of events as tickets move from creation to closure. If we can predict the *next* activity in that path, supervisors get a clearer picture of workload, bottlenecks, and likely outcomes. This project builds an end-to-end system that learns those patterns from a real Help Desk Event Log using a Long Short-Term Memory (LSTM) network, then exposes the trained model through a clean Flask web application. Users build a short history of previous activities and receive the most probable next activity with a confidence score. On evaluation, the model reaches about **79% overall accuracy**, with strong performance on frequent workflow steps such as *Closed*, *Resolve ticket*, and *Take in charge ticket*.

---

## 1. Introduction

### 1.1 Background

Modern IT organizations run on ticketing tools. Every time an agent assigns seriousness, takes a ticket in charge, waits for a customer, or closes a case, the system records an event. Over months and years, those events form a rich history of how work actually flows—not how a process manual says it *should* flow.

Process mining and predictive monitoring grew out of exactly this observation. Instead of only drawing static process maps, researchers started asking forward-looking questions:

- What is the most likely next step?
- How long will this case take?
- Will this ticket escalate?

This project focuses on the first question: **next activity prediction**.

### 1.2 Motivation

For a help desk, even a reasonably accurate next-step prediction is useful. It can:

- Help team leads anticipate which queues will get busy
- Support junior agents with “what usually happens next” guidance
- Feed dashboards that highlight unusual paths early
- Demonstrate how deep learning can sit on top of operational logs, not only academic benchmarks

The dataset used here comes from a real Italian company’s help desk log. That matters. Synthetic toy sequences are easy to overfit; real logs are messy, imbalanced, and full of rare activities—exactly the conditions a practical model must survive.

### 1.3 Problem Statement

Given a sequence of past activities for a ticket (case), predict the **next activity** from a fixed vocabulary of workflow labels.

Formally, if a case has activities  
\( a_1, a_2, \ldots, a_t \),  
the model estimates  

\[
\hat{a}_{t+1} = \arg\max_{a \in A} P(a \mid a_1, a_2, \ldots, a_t)
\]

where \( A \) is the set of known activities (14 labels in this project).

### 1.4 Objectives

1. Understand and describe the Help Desk Event Log dataset.
2. Perform exploratory analysis of activities, cases, and imbalance.
3. Convert case histories into supervised next-activity sequences.
4. Train / use an LSTM classifier for sequence prediction.
5. Evaluate with accuracy, confusion matrix, and classification report.
6. Deploy a production-style Flask website for interactive prediction and result visualization.

### 1.5 Scope

**In scope**

- Next activity prediction from activity sequences only
- Web UI for sequence building, prediction, results, and model information
- Offline evaluation artifacts (graphs, confusion matrix, report)

**Out of scope**

- Remaining-time prediction
- Resource / agent recommendation
- Online retraining inside the web app
- Multi-attribute sequence models (product, seriousness, etc. as extra inputs)

### 1.6 Organization of the Report

The remaining chapters cover literature, dataset, EDA, methodology, architecture, model development, results, conclusion, and future work. Diagrams and website screenshots are included wherever they help the reader follow the story.

---

## 2. Literature Survey

### 2.1 Process Mining and Predictive Monitoring

Process mining sits between data mining and business process management. Foundational work by van der Aalst and others showed that event logs can discover process models, check conformance, and enhance models with performance insights. Predictive process monitoring extends this by forecasting future behavior of running cases—next event, outcome, or remaining time.

Survey papers in this area repeatedly note that sequence models outperform flat classifiers when order matters. A ticket that goes *Assign seriousness → Wait* is not the same as one that goes *Assign seriousness → Take in charge ticket*, even if both share the same activities in a bag-of-words sense.

### 2.2 Classical Approaches

Earlier predictive monitoring used:

- **Transition systems / Markov chains** — simple and interpretable, but weak with long memory
- **Sequence databases + classifiers** (RF, SVM) on engineered prefixes
- **Hidden Markov Models** — probabilistic, but limited representation power for complex logs

These methods work on smaller logs, yet they struggle when activity vocabularies grow and paths become diverse.

### 2.3 Deep Learning for Next-Event Prediction

Recurrent Neural Networks, especially **LSTM** and **GRU**, became popular for next-event prediction because they keep a memory cell across time steps. Tax et al. and related process-mining deep learning studies showed competitive results for next activity and suffix prediction on public logs (Helpdesk, BPI Challenge logs, and others).

Why LSTM fits this problem:

- Ticket workflows are ordered
- Relevant context may sit several steps earlier
- Padding + embedding turns categorical activities into learnable vectors
- Softmax over activities gives calibrated class probabilities useful for confidence display

### 2.4 Web Deployment of ML Models

Publishing a notebook accuracy score is not the same as delivering a usable system. Industry and academic demos increasingly wrap models with REST APIs (Flask / FastAPI) and dashboards. That packaging step forces clear contracts: how input is encoded, how padding works, and how errors are returned—details that matter when someone else runs the project during evaluation.

### 2.5 Gap Addressed by This Project

Many student projects stop at model training. This work closes the loop:

**raw log → sequences → LSTM → metrics → interactive website**

The website does not retrain the model; it loads `lstm_model.keras`, `encoder.pkl`, and `max_length.pkl` once at startup and serves predictions immediately.

---

## 3. Dataset Description

### 3.1 Source

**Dataset name:** Help Desk Event Log belonging to an Italian Company  
**Primary file used:** `final.csv`  
**Domain:** IT / software support ticket lifecycle  

This is a publicly discussed process mining log: each row is an event belonging to a case (ticket).

### 3.2 Size and Basic Stats

| Property | Value |
|----------|-------|
| Total events | 21,348 |
| Total cases (tickets) | 4,580 |
| Distinct activities | 14 |
| Approximate time span | Jan 2010 – Jan 2014 |
| Next-activity sequences built | ~16,768 |
| Max sequence length used | 14 |

### 3.3 Attributes

The CSV contains multiple columns. The prediction pipeline mainly uses **Case ID** and **Activity**. Other fields provide useful context for EDA and business understanding:

| Attribute | Role |
|-----------|------|
| Case ID | Groups events into one ticket lifecycle |
| Activity | Workflow step name (model target / input) |
| Resource | Who performed the step |
| Complete Timestamp | When the activity finished |
| Variant / Variant index | Path variant metadata |
| seriousness, seriousness_2 | Ticket severity related fields |
| customer, product | Business context |
| responsible_section, support_section, workgroup | Organizational units |
| service_level, service_type | Service classification |

### 3.4 Activity Vocabulary

The trained `LabelEncoder` knows these 14 activities:

1. Assign seriousness  
2. Closed  
3. Create SW anomaly  
4. DUPLICATE  
5. INVALID  
6. Insert ticket  
7. RESOLVED  
8. Require upgrade  
9. Resolve SW anomaly  
10. Resolve ticket  
11. Schedule intervention  
12. Take in charge ticket  
13. VERIFIED  
14. Wait  

### 3.5 How Sequences Are Formed

For each Case ID, events are ordered in time. If a case has activities  

`[A, B, C, D]`,  

training pairs become:

- `[A] → B`
- `[A, B] → C`
- `[A, B, C] → D`

Each prefix is encoded to integers and padded to length 14. That produces a supervised classification dataset suitable for LSTM training and evaluation.

### 3.6 Class Imbalance (Important Reality Check)

Real help desk logs are heavily skewed. A few activities dominate:

| Activity | Approx. count |
|----------|----------------|
| Take in charge ticket | 5,060 |
| Resolve ticket | 4,983 |
| Assign seriousness | 4,938 |
| Closed | 4,574 |
| Wait | 1,463 |
| Require upgrade | 119 |
| Insert ticket | 118 |
| Create SW anomaly | 67 |

Rare labels such as *DUPLICATE*, *INVALID*, or *VERIFIED* appear far less often. This imbalance later explains why overall accuracy can look good while macro-average F1 stays low.

---

## 4. Exploratory Data Analysis

### 4.1 Goals of EDA

Before trusting any neural network, we need a feel for the log:

- Which steps are common?
- How long are cases?
- Are there noisy or duplicate-looking transitions?
- Is the prediction problem even learnable from activity order alone?

### 4.2 Activity Frequency Distribution

The activity distribution plot (included in the website About / Model pages) shows a classic long-tail shape. Four activities account for most of the mass. That means a naive baseline that always predicts a frequent class can already look “okay,” so beating that baseline with sequence context is the real win.

![Activity Distribution](static/images/activity_distribution.png)

**Figure 4.1:** Activity frequency distribution in the Help Desk Event Log.

### 4.3 Case-Level Observations

- Many tickets follow short, repetitive happy paths (assign → take in charge → resolve → closed).
- Some tickets loop (multiple *Take in charge ticket* events, waiting periods, upgrades).
- Extremely rare activities contribute little training signal; the model often cannot reliably predict them.

### 4.4 Implications for Modeling

EDA pushed three design choices:

1. **Use sequences, not single events** — order carries meaning.  
2. **Pad / truncate to a fixed length (14)** — needed for batching neural nets.  
3. **Report both accuracy and per-class metrics** — accuracy alone hides rare-class failure.

---

## 5. Methodology

### 5.1 Overall Approach

The methodology follows a standard applied ML lifecycle adapted to event logs:

1. Collect / load the event log  
2. Clean and validate activity labels  
3. Encode activities  
4. Build prefix → next-activity samples  
5. Pad sequences  
6. Train or load LSTM classifier  
7. Evaluate on a hold-out split  
8. Deploy inference through Flask  

### 5.2 Preprocessing Steps

1. **Load CSV** and keep rows with valid Case ID and Activity.  
2. **Filter** activities to those present in the encoder vocabulary.  
3. **Sort** events within each case by timestamp (when available).  
4. **Encode** activity strings to integers with `LabelEncoder`.  
5. **Generate** supervised pairs from prefixes.  
6. **Pad** with pre-padding to `max_length = 14`.  
7. **Split** into train and test sets for evaluation.

### 5.3 Why Pre-padding?

Pre-padding places real activities toward the end of the vector. For many RNN setups this helps the network “see” recent context closer to the final hidden state used for classification. Truncation also keeps only the most recent 14 steps when histories are longer.

### 5.4 Inference Methodology (Website)

At prediction time the app:

1. Accepts a user-built list of previous activities  
2. Validates names against `encoder.classes_`  
3. Transforms to integers  
4. Pads to length 14  
5. Runs `model.predict`  
6. Takes `argmax` of softmax probabilities  
7. Inverse-transforms the class id back to an activity name  
8. Returns prediction + confidence (%)

This is intentionally the same mathematical path used during evaluation—so demo behavior matches report metrics as closely as possible.

### 5.5 Project Workflow Diagram

![Workflow Diagram](static/images/workflow_diagram.png)

**Figure 5.1:** End-to-end project workflow from raw event log to deployed web application.

---

## 6. System Architecture

### 6.1 High-Level Architecture

The system has three layers:

1. **Data / Model layer** — CSV log, trained Keras model, encoder, max length, metrics images  
2. **Backend layer** — Flask app that loads artifacts once and exposes pages + JSON API  
3. **Frontend layer** — multipage responsive dashboard (Home, Predict, About, Results, Model Information)

### 6.2 Backend Components

| Component | Responsibility |
|-----------|----------------|
| `app.py` | Routes, prediction helpers, template context |
| `lstm_model.keras` | Trained LSTM weights/architecture |
| `encoder.pkl` | Activity ↔ integer mapping |
| `max_length.pkl` | Padding length (14) |
| `classification_report.txt` | Per-class metrics shown on Home |
| `dataset_stats.pkl` | Cached dataset summary numbers |

Important design choice: **the model is loaded once at startup**, not on every request. That keeps latency acceptable and avoids repeated TensorFlow initialization cost.

### 6.3 Frontend Pages

| Page | Purpose |
|------|---------|
| Home | Project intro, highlights, animated classification report |
| Predict | Sequence builder + live prediction + session history |
| About | Narrative + dataset information |
| Results | Accuracy graph, loss graph, confusion matrix, metric cards |
| Model Information | Algorithm details, artifacts, activity vocabulary |

### 6.4 API Contract

`POST /api/predict`

Request:

```json
{
  "activities": ["Assign seriousness", "Take in charge ticket"]
}
```

Response:

```json
{
  "success": true,
  "prediction": "Resolve ticket",
  "confidence": 69.37,
  "sequence_length": 2,
  "input_sequence": ["Assign seriousness", "Take in charge ticket"]
}
```

### 6.5 Architecture Qualities

- **Separation of concerns:** UI never talks to TensorFlow directly  
- **Safety:** invalid activities return JSON errors instead of crashing  
- **Explainability for demos:** confidence bar + history table  
- **Reproducibility:** frozen artifacts; website does not retrain  

---

## 7. Model Development

### 7.1 Model Choice: LSTM

An LSTM cell maintains a cell state and gates (forget, input, output). In plain language: it learns what to remember from earlier ticket steps and what to ignore. That is a natural fit for workflow prediction, where an early *Assign seriousness* can still influence a later transition.

### 7.2 LSTM Architecture Used in This Project

Conceptually the network follows:

**Input sequence (length 14)**  
→ **sequence representation / embedding style encoding**  
→ **LSTM layer(s) for temporal features**  
→ **Dense layer**  
→ **Softmax over 14 activities**

![LSTM Architecture](static/images/lstm_architecture.png)

**Figure 7.1:** Logical LSTM architecture for next activity prediction.

### 7.3 Training Setup (Conceptual)

While the deployed app does not retrain, the model development stage typically used:

- **Loss:** categorical cross-entropy  
- **Metric:** accuracy  
- **Output classes:** 14  
- **Input shape:** `(None, 14)`  
- **Train/validation monitoring:** accuracy & loss curves over epochs  

Artifacts saved after training:

- `lstm_model.keras`
- `encoder.pkl`
- `max_length.pkl`

### 7.4 Why Not Retrain in the Website?

Retraining on every demo machine is slow, fragile, and unnecessary for evaluation. The internship goal is to show a complete predictive product: fixed model + trustworthy UI + transparent metrics.

### 7.5 Application Integration

`generate_plots.py` (optional utility) rebuilds evaluation charts from the CSV and model. The Flask app reads those images on the Results page and parses `classification_report.txt` for the Home page table.

---

## 8. Results and Discussion

### 8.1 Headline Metrics

From the classification report on the evaluation set:

| Metric | Value |
|--------|-------|
| Overall accuracy | **0.79 (79%)** |
| Weighted precision | 0.72 |
| Weighted recall | 0.79 |
| Weighted F1-score | 0.74 |
| Macro precision | 0.32 |
| Macro recall | 0.29 |
| Macro F1-score | 0.28 |
| Support (test samples) | 3,225 |

A separate hold-out script run during website preparation measured around **80.05%** accuracy depending on split randomness—consistent with the ~79% report figure.

### 8.2 Accuracy Graph

![Accuracy Graph](static/images/accuracy_graph.png)

**Figure 8.1:** Training vs validation accuracy over epochs.

**Discussion:**  
Both curves rise quickly in the first epochs and then flatten near the high‑70% / ~80% region. Validation accuracy stays close to training accuracy, which is a healthy sign: the network is not wildly overfitting in the classic “train 99%, val 60%” sense. The early jump suggests the dominant workflow patterns are learnable fast; later epochs mainly polish decision boundaries.

### 8.3 Loss Graph

![Loss Graph](static/images/loss_graph.png)

**Figure 8.2:** Training vs validation loss over epochs.

**Discussion:**  
Loss drops sharply at the beginning, then decreases slowly. Training and validation losses stay near each other after the first couple of epochs. That alignment supports the accuracy plot story: the model converges to a stable regime rather than memorizing only the training prefixes.

### 8.4 Confusion Matrix

![Confusion Matrix](static/images/confusion_matrix.png)

**Figure 8.3:** Confusion matrix of predicted vs actual next activities (class ids 0–9 shown in the exported figure; full label mapping is in the encoder).

**Discussion:**  
Dark cells on the diagonal mean correct predictions. The strongest diagonals correspond to frequent classes—exactly what we expect under imbalance. Off-diagonal mass shows where the model confuses similar lifecycle steps. In practical terms: the system is reliable for common paths and weaker on rare activities that barely appear in training.

### 8.5 Per-Class Classification Report (Selected)

| Class ID | Activity (encoder mapping) | Precision | Recall | F1 | Support |
|----------|----------------------------|-----------|--------|----|---------|
| 0 | Assign seriousness | 0.82 | 0.16 | 0.26 | 90 |
| 1 | Closed | 0.92 | 1.00 | 0.96 | 908 |
| 9 | Resolve ticket | 0.66 | 0.88 | 0.75 | 938 |
| 11 | Take in charge ticket | 0.83 | 0.85 | 0.84 | 950 |
| 13 | Wait | 0.00 | 0.00 | 0.00 | 297 |
| 2 / 6 / 7 / 8 / 12 | Rare classes | 0.00 | 0.00 | 0.00 | very small |

**Reading this honestly:**  
*Closed* is predicted extremely well. *Take in charge ticket* and *Resolve ticket* are solid. *Assign seriousness* has decent precision but poor recall—when the true next step is assign-seriousness, the model often misses it, yet when it predicts that class it is often right. Several rare classes score zero; with 1–22 samples, there is almost nothing to learn.

This is not a failure of the website; it is a property of the data. Any serious discussion section should say that out loud.

### 8.6 Website Screenshots

Capture these from the running app at `http://127.0.0.1:5000` for the final bound report / PPT. Suggested figures:

1. **Home page** — hero + classification report table  
2. **Predict page** — sequence builder with a successful prediction  
3. **Results page** — accuracy, loss, confusion matrix together  
4. **Model Information page** — artifacts and activity tags  
5. **About page** — dataset stats cards  

Placeholder / generated preview cards also exist under `static/images/screenshot_*.png` if temporary figures are needed before final screen capture.

**Figure 8.4 (recommended):** Home page with classification report.  
**Figure 8.5 (recommended):** Predict page showing sequence → prediction → confidence.  
**Figure 8.6 (recommended):** Results dashboard with the three evaluation graphs.

### 8.7 Qualitative Demo Behavior

Example (actual API behavior observed during development):

- Input: `["Assign seriousness"]`  
- Output: often `Take in charge ticket` with high confidence (~84%)

That matches common sense in help desk flows: after seriousness is assigned, someone usually takes the ticket in charge.

### 8.8 Discussion Summary

| Strength | Limitation |
|----------|------------|
| Strong accuracy on frequent activities | Weak / zero scores on rare classes |
| Stable train/val curves | Macro F1 remains low due to imbalance |
| End-to-end deployable demo | Uses activity sequence only (no extra attributes) |
| Clear confidence output for users | Confidence can be over-optimistic on ambiguous prefixes |

---

## 9. Conclusion

This internship project set out to predict the next software help-desk activity from historical event sequences and to package that capability as a usable web system. Both parts were delivered.

On the modeling side, an LSTM classifier trained on the Italian Help Desk Event Log reaches roughly **79% accuracy**. Learning curves show quick convergence and closely aligned training/validation behavior. The confusion matrix and classification report make the success conditional: frequent lifecycle steps are predicted well; rare steps are not. That is an honest outcome for an imbalanced real-world log.

On the systems side, the Flask application loads the frozen model artifacts once, lets users build multi-step activity sequences, and returns predictions with confidence scores. Supporting pages present dataset context, model information, and evaluation graphics—so a reviewer can see not only a demo button, but the evidence behind it.

In short, the project demonstrates a complete applied pipeline:

**event log → sequence learning → rigorous metrics → interactive product.**

---

## 10. Future Scope

There are several natural extensions if this work continues beyond the internship:

1. **Handle class imbalance explicitly**  
   Class weights, focal loss, oversampling rare prefixes, or hierarchical prediction (frequent vs rare heads).

2. **Richer input features**  
   Add seriousness, product, service level, or resource as side inputs alongside the activity sequence.

3. **Deeper / alternative architectures**  
   Stacked LSTMs, bidirectional LSTM, GRU, or Transformer encoders for longer dependencies.

4. **Remaining-time and outcome prediction**  
   Predict not only the next activity but also expected closure time or final status.

5. **Calibrated confidence**  
   Temperature scaling or conformal prediction so the UI confidence bar better matches true correctness likelihood.

6. **Production hardening**  
   Dockerize the app, add authentication, log predictions, and set up monitoring for drift when real ticket distributions change.

7. **Explainability**  
   Attention weights or prefix contribution views so analysts can see *why* the model preferred one next step.

8. **Human-in-the-loop feedback**  
   Allow agents to confirm or correct predictions and periodically fine-tune the model.

---

## Appendix A — How to Run the Application

```bash
py -3.12 -m pip install -r requirements.txt
py -3.12 app.py
```

Open: [http://127.0.0.1:5000](http://127.0.0.1:5000)

> Use Python 3.9–3.12. TensorFlow does not support Python 3.14 at the time of this project.

## Appendix B — Key Project Files

```text
project/
├── app.py
├── lstm_model.keras
├── encoder.pkl
├── max_length.pkl
├── classification_report.txt
├── generate_plots.py
├── Project_Report.md          ← this document
├── templates/                 ← Home, Predict, About, Results, Model
└── static/images/
    ├── workflow_diagram.png
    ├── lstm_architecture.png
    ├── accuracy_graph.png
    ├── loss_graph.png
    ├── confusion_matrix.png
    └── activity_distribution.png
```

## Appendix C — Figure Checklist for Submission

- [x] Workflow Diagram — `static/images/workflow_diagram.png`  
- [x] LSTM Architecture — `static/images/lstm_architecture.png`  
- [x] Accuracy Graph — `static/images/accuracy_graph.png`  
- [x] Loss Graph — `static/images/loss_graph.png`  
- [x] Confusion Matrix — `static/images/confusion_matrix.png`  
- [ ] Website Screenshots — capture from live UI for final PDF/Word binding  

---

**Declaration (suggested text for your bound report):**  
*This project report is submitted as part of the Batch 5 Internship. The model artifacts and evaluation figures included here correspond to the Software Behavior Prediction system developed and demonstrated during the internship period.*

---

*End of Report*
