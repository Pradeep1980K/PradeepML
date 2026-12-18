# PradeepML

### A Machine Learning Framework Built from Scratch Using Python and NumPy

PradeepML is an educational machine learning framework developed using Python and NumPy. It implements fundamental machine learning algorithms, preprocessing techniques, model evaluation metrics, dataset loading and machine learning pipelines.

The objective of this project is to understand how machine learning algorithms work internally by implementing their core logic from scratch.

## Features

### Machine Learning Algorithms
- Linear Regression
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree Classifier
- Random Forest Classifier

### Data Preprocessing
- StandardScaler
- MinMaxScaler
- SimpleImputer
- LabelEncoder

### Model Selection
- Train-test splitting
- Reusable preprocessing and model pipelines

### Evaluation Metrics

**Regression**
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared Score

**Classification**
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

### Dataset Handling
- CSV dataset loading using Python's CSV module and NumPy.

## Project Structure

```text
PradeepML/
├── src/
│   └── pradeepml/
│       ├── models/
│       ├── base.py
│       ├── dataset.py
│       ├── evaluation.py
│       ├── preprocessing.py
│       ├── model_selection.py
│       └── pipeline.py
│
├── examples/
│   ├── student_data.csv
│   ├── first_model.py
│   └── complete_workflow.py
│
├── tests/
│   ├── test_evaluation.py
│   └── test_dataset_loader.py
│
├── .gitignore
└── README.md
```

## Technologies Used

- Python
- NumPy
- Pytest
- Git and GitHub
- Visual Studio Code

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Pradeep1980K/PradeepML.git
```

### 2. Navigate to the project

```bash
cd PradeepML
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment (Windows)

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
python -m pip install numpy pytest
```

## Running Examples

Explore the Python scripts in the `examples/` directory to understand how the implemented algorithms and preprocessing components work.

Start with:

```bash
python examples/first_model.py
```

You can also explore the integrated workflow:

```bash
python examples/complete_workflow.py
```

## Running Tests

Run the automated test suite from the project root:

```bash
python -m pytest tests/ -v
```

The current test suite includes tests for classification evaluation metrics and CSV dataset loading.

## Project Goals

PradeepML was created to strengthen understanding of machine learning concepts through practical implementation rather than relying entirely on existing machine learning libraries.

## Current Limitations and Future Improvements

- Expand automated test coverage across all algorithms and preprocessing components.
- Improve Random Forest with feature subsampling.
- Add support for additional algorithms.
- Improve dataset handling and validation.
- Introduce package installation and distribution.
- Expand documentation and usage examples.

## Author

**Pradeep Kumar**

Computer Science Engineer | MBA Business Analytics Student

---

*PradeepML is an educational project under active development. Features and APIs may evolve as the framework improves.*
