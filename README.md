# 🩺 MediVA — AI-Powered Multi-Cancer Detection & Medical Assistance System

## 📌 Overview

**MediVA** is an AI-powered multi-cancer detection and medical assistance system designed to analyze medical images and assist in the preliminary identification of different types of cancer.

The project combines **Deep Learning, Computer Vision, LangChain, and LangGraph** to create a unified AI pipeline capable of handling multiple cancer detection models.

The system is being developed to support four major cancer categories:

* 🫁 **Lung Cancer**
* 🎗️ **Breast Cancer**
* 🧴 **Skin Cancer**
* 🩸 **Blood Cancer**

Each cancer type uses a specialized machine learning/deep learning model trained on its respective medical dataset.

The long-term goal of MediVA is to provide a single platform where a user can submit a relevant medical image, the system identifies the appropriate cancer detection model, performs the prediction, and presents the result in a structured and understandable format.

> ⚠️ **Disclaimer:** MediVA is an academic/research project intended for educational and demonstration purposes. It is not a replacement for professional medical diagnosis or clinical decision-making.

---

# 🚨 Problem Statement

Cancer detection often requires analyzing medical images and identifying patterns that may indicate abnormal tissue or disease.

Different cancers require different types of medical imaging and specialized detection models. Managing multiple independent models can make the overall system complicated.

A unified system is therefore required that can:

* Accept medical images from the user
* Identify the type of analysis required
* Route the image to the appropriate cancer model
* Perform AI-based prediction
* Display prediction probabilities/confidence
* Provide a structured result
* Maintain a scalable architecture for adding future cancer models

MediVA addresses this challenge by combining multiple specialized AI models into a single intelligent workflow.

---

# 💡 Proposed Solution

MediVA uses a **multi-model AI architecture** where each cancer type has its own specialized detection model.

The system is designed around the following concept:

```text
                    User
                     |
                     ▼
                MediVA UI
                     |
                     ▼
             Image Upload
                     |
                     ▼
            AI Orchestrator
            (LangGraph)
                     |
        ┌────────────┼────────────┐
        │            │            │
        ▼            ▼            ▼
     Lung          Breast       Skin
     Model         Model        Model
        │            │            │
        └────────────┼────────────┘
                     │
                     ▼
               Blood Model
                     |
                     ▼
             Prediction Result
                     |
                     ▼
          Result / AI Explanation
```

The final architecture will use **LangGraph as the workflow/orchestration layer** and **LangChain components where LLM-based reasoning or structured response generation is required**.

---

# 🧠 Cancer Detection Models

MediVA is being developed with four major cancer detection modules.

## 🫁 1. Lung Cancer Detection

The lung cancer module analyzes **lung CT/X-ray images** and classifies them into:

* Benign
* Malignant
* Normal

### Model

The current lung model uses:

* **MobileNetV2**
* Transfer Learning
* Image preprocessing
* Data augmentation
* Class weighting
* Fine-tuning

### Current Lung Model

```text
Input Image
     |
     ▼
Image Preprocessing
     |
     ▼
MobileNetV2
     |
     ▼
Global Average Pooling
     |
     ▼
Batch Normalization
     |
     ▼
Dense Layer
     |
     ▼
Softmax
     |
     ▼
Benign / Malignant / Normal
```

### Current Validation Performance

The current Lung V3 model achieved approximately:

**94.09% validation accuracy**

Class-wise performance:

| Class     | Recall |
| --------- | -----: |
| Benign    | 83.33% |
| Malignant | 97.35% |
| Normal    | 92.77% |

---

# 🎗️ 2. Breast Cancer Detection

The breast cancer module is designed to analyze breast medical images and classify them according to the trained breast cancer model.

The current project contains a breast cancer model and corresponding prediction/testing pipeline.

The breast cancer module will eventually be connected to the same MediVA orchestration workflow as the lung model.

```text
Breast Image
     |
     ▼
Preprocessing
     |
     ▼
Breast Cancer Model
     |
     ▼
Prediction
     |
     ▼
Result
```

---

# 🧴 3. Skin Cancer Detection

The skin cancer module analyzes skin lesion images using a trained deep learning model.

The project currently contains a trained skin cancer model.

The model is intended to classify uploaded skin images according to the classes used during model training.

```text
Skin Lesion Image
       |
       ▼
Image Preprocessing
       |
       ▼
Skin Cancer Model
       |
       ▼
Prediction
       |
       ▼
Result
```

The skin model will be integrated into the common MediVA workflow along with the lung, breast, and blood models.

---

# 🩸 4. Blood Cancer Detection

The blood cancer module is the next major model being added to MediVA.

It will analyze blood-cell or blood-smear images using a dedicated deep learning model.

The planned workflow is:

```text
Blood Image
     |
     ▼
Image Preprocessing
     |
     ▼
Blood Cancer Model
     |
     ▼
Prediction
     |
     ▼
Result
```

The blood cancer model will be trained separately using an appropriate blood-cell cancer dataset and then integrated into the MediVA pipeline.

---

# 🤖 LangChain & LangGraph Integration

The four cancer models will not be treated as one single neural network.

Instead, they will work as **specialized AI components** inside a common orchestration workflow.

### Why LangGraph?

LangGraph will be used to control the flow of the application.

It can determine:

* Which cancer model should process the image
* Which prediction pipeline should be executed
* How the result should move through the workflow
* How the final response should be generated

### Proposed Workflow

```text
                         START
                           |
                           ▼
                    User Image Upload
                           |
                           ▼
                    Image / Input Node
                           |
                           ▼
                   Cancer Type Router
                           |
          ┌────────────────┼────────────────┐
          │                │                │
          ▼                ▼                ▼
       Lung Model      Breast Model     Skin Model
          │                │                │
          │                │                │
          └────────────────┼────────────────┘
                           │
                           ▼
                      Blood Model
                           |
                           ▼
                  Prediction Processing
                           |
                           ▼
                  Result Validation
                           |
                           ▼
                 LangChain AI Layer
                           |
                           ▼
                  Structured Explanation
                           |
                           ▼
                          END
```

---

# 🔀 LangGraph Architecture

The planned LangGraph workflow will contain specialized nodes.

## 1. Input Node

Responsibilities:

* Receive uploaded image
* Validate image format
* Prepare image for processing

---

## 2. Cancer Type Router

Responsibilities:

* Determine which cancer analysis should be performed
* Route the request to the appropriate model

Possible routes:

```text
Lung
  ↓
Lung Cancer Model

Breast
  ↓
Breast Cancer Model

Skin
  ↓
Skin Cancer Model

Blood
  ↓
Blood Cancer Model
```

---

## 3. Model Prediction Nodes

Each cancer model will have its own processing node.

```text
Lung Prediction Node
Breast Prediction Node
Skin Prediction Node
Blood Prediction Node
```

Each node will:

* Load the corresponding trained model
* Preprocess the input
* Perform prediction
* Generate class probabilities
* Return structured prediction data

---

# 🔗 LangChain Layer

LangChain will be used where language-model-based processing is required.

The LangChain layer can convert raw model output such as:

```text
Prediction: Malignant
Confidence: 96.83%
```

into a structured response such as:

```text
Analysis Completed

Detected Category:
Malignant

Model Confidence:
96.83%

Note:
This result is generated by an AI model
and should not be treated as a clinical diagnosis.
```

The LLM layer will **not replace the trained cancer detection models**.

Instead:

```text
Deep Learning Model
        ↓
Prediction
        ↓
LangChain
        ↓
Structured Explanation
```

---

# 🏗️ Overall System Architecture

```text
                         ┌─────────────────────┐
                         │       MediVA        │
                         │     Web Interface   │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │   Image Upload      │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │     LangGraph       │
                         │   AI Orchestrator   │
                         └──────────┬──────────┘
                                    │
                         ┌──────────┴──────────┐
                         │   Cancer Router     │
                         └──────────┬──────────┘
                                    │
             ┌──────────────┬───────┼────────┬──────────────┐
             ▼              ▼       ▼        ▼              │
        ┌─────────┐   ┌─────────┐ ┌──────┐ ┌─────────┐      │
        │  Lung   │   │ Breast  │ │ Skin │ │  Blood  │      │
        │  Model  │   │  Model  │ │Model │ │  Model  │      │
        └────┬────┘   └────┬────┘ └──┬───┘ └────┬────┘      │
             │              │         │          │           │
             └──────────────┴─────────┴──────────┘           │
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ Prediction Results  │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │     LangChain       │
                         │ Explanation Layer   │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │   MediVA Result     │
                         │      Interface      │
                         └─────────────────────┘
```

---

# 🛠️ Technologies Used

## Frontend

* HTML
* CSS
* JavaScript

## Backend / Application

* Python
* Flask

## Machine Learning / Deep Learning

* TensorFlow
* Keras
* NumPy
* Pandas
* Scikit-learn
* MobileNetV2
* Transfer Learning

## AI Orchestration

* LangChain
* LangGraph

## Development

* VS Code
* Python Virtual Environment
* Git
* GitHub

---

# 📂 Project Structure

The project is being organized around individual cancer models and a common MediVA application layer.

```text
MediVA/

│
├── dataset/
│   ├── lung/
│   │   ├── IQOTH_NCCD/
│   │   ├── external_train/
│   │   └── lung_test/
│   │
│   ├── breast/
│   │   └── BUSI/
│   │
│   ├── skin/
│   │   └── HAM10000/
│   │
│   └── blood/
│       └── blood_dataset/
│
├── models/
│   ├── lung_cancer_model_v3.keras
│   ├── lung_cancer_model_v3_best.keras
│   ├── breast_cancer_model.keras
│   ├── skin_cancer_model.keras
│   └── blood_cancer_model.keras
│
├── templates/
│
├── static/
│
├── uploads/
│
├── agents/
│   ├── cancer_router.py
│   ├── lung_agent.py
│   ├── breast_agent.py
│   ├── skin_agent.py
│   ├── blood_agent.py
│   └── result_agent.py
│
├── graph/
│   ├── state.py
│   ├── nodes.py
│   └── workflow.py
│
├── train_lung_v3.py
├── train_breast.py
├── train_skin.py
├── train_blood.py
│
├── predict_lung_v3.py
├── predict_breast.py
├── predict_skin.py
├── predict_blood.py
│
├── evaluate_lung_v3.py
├── evaluate_breast.py
├── evaluate_skin.py
├── evaluate_blood.py
│
├── app.py
├── requirements.txt
└── README.md
```

---

# 🔄 Complete MediVA Pipeline

The final system is planned to follow this pipeline:

```text
              USER
                |
                ▼
        Upload Medical Image
                |
                ▼
         MediVA Interface
                |
                ▼
         LangGraph Router
                |
       ┌────────┼────────┐
       ▼        ▼        ▼
     Lung     Breast    Skin
       │        │        │
       └────────┼────────┘
                │
                ▼
              Blood
                │
                ▼
       Selected AI Model
                |
                ▼
        Prediction Engine
                |
                ▼
       Confidence / Classes
                |
                ▼
         LangChain Layer
                |
                ▼
       Structured AI Response
                |
                ▼
           MediVA UI
```

---

# 📊 Model Development Pipeline

Each cancer model follows a similar development process:

```text
Dataset Collection
        ↓
Dataset Organization
        ↓
Data Cleaning
        ↓
Train / Validation Split
        ↓
Image Preprocessing
        ↓
Data Augmentation
        ↓
Model Training
        ↓
Model Evaluation
        ↓
Fine-Tuning
        ↓
Best Model Selection
        ↓
External Testing
        ↓
Integration with MediVA
```

---

# 🧪 Model Testing

Each model is tested independently before being connected to the main MediVA system.

Testing includes:

* Individual image prediction
* Multiple image testing
* Validation accuracy
* Precision
* Recall
* F1-score
* Confusion matrix
* Class-wise performance
* External image testing

This ensures that individual models are working correctly before they are integrated into the LangGraph workflow.

---

# 🎯 Current Development Status

| Module                   | Status            |
| ------------------------ | ----------------- |
| MediVA Frontend          | ✅ Implemented     |
| Lung Cancer Model        | ✅ Developed       |
| Lung V3 Evaluation       | ✅ Completed       |
| Lung External Testing    | ✅ Completed       |
| Breast Cancer Model      | ✅ Developed       |
| Skin Cancer Model        | ✅ Developed       |
| Blood Cancer Model       | 🔄 In Development |
| LangChain Integration    | 🔄 Planned        |
| LangGraph Workflow       | 🔄 Planned        |
| Unified MediVA Pipeline  | 🔄 Planned        |
| Final End-to-End Testing | ⏳ Pending         |

---

# 🚀 Future Enhancements

Planned improvements include:

* Complete blood cancer model
* LangGraph-based model routing
* LangChain-powered result explanation
* Unified four-cancer prediction workflow
* Improved UI/UX
* Prediction history
* Model confidence visualization
* Explainable AI features
* Patient-friendly result summaries
* Database integration
* Authentication
* Deployment as a web application

---

# 🎯 Project Goal

The primary goal of **MediVA** is to demonstrate how multiple specialized deep learning models can be combined with modern AI orchestration frameworks to create a unified medical image analysis platform.

Instead of maintaining four completely separate applications, MediVA aims to provide a single intelligent interface capable of connecting:

**🫁 Lung + 🎗️ Breast + 🧴 Skin + 🩸 Blood**

through a common **LangGraph + LangChain architecture**.

The project demonstrates the integration of:

**Computer Vision + Deep Learning + AI Agents + Workflow Orchestration + Web Development**

into one unified healthcare-focused AI system.

---

# ⚠️ Disclaimer

MediVA is developed strictly for **educational, research, and demonstration purposes**.

The predictions generated by the system should **not be considered a medical diagnosis** and should not be used as a substitute for examination or advice from qualified healthcare professionals.

---

# 👨‍💻 Project

**MediVA — AI-Powered Multi-Cancer Detection & Medical Assistance System**

### Cancer Models

🫁 Lung Cancer
🎗️ Breast Cancer
🧴 Skin Cancer
🩸 Blood Cancer

### Core Technologies

**Python • TensorFlow • Keras • Flask • LangChain • LangGraph • HTML • CSS • JavaScript**
