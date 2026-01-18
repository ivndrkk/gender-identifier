# Gender Identifier AI

A terminal-based machine learning application that predicts gender based on physical parameters using a **Random Forest Classifier**.

## Demo
<img width="912" height="745" alt="image" src="https://github.com/user-attachments/assets/bce61bf2-c6e4-42ba-92ff-d21c43a9d858" />
<img width="847" height="579" alt="image" src="https://github.com/user-attachments/assets/fe757237-0471-422c-ae3b-7523f59a4bd8" />

## What it does

The application uses an ensemble of decision trees to classify gender based on three key features. It is specifically tuned to handle "edge cases" where traditional logic might fail (e.g., tall/lean individuals).

* **Smart Classification:** Uses `RandomForestClassifier` with 100 estimators for high stability.
* **Feature Analysis:** Evaluates Height (cm), Weight (kg), and Shoe Size (EU).
* **Confidence Scoring:** Provides a percentage-based certainty for every prediction.
* **Standalone:** Can be compiled into a single `.exe` file with an embedded dataset.
* **Enhanced UX:** Color-coded terminal interface with step-by-step loading status.

## Logic & Training


The model is trained on a dataset of **200+ real and synthetic samples**. Unlike a simple Decision Tree, the Random Forest:
1.  Creates 100 different trees, each looking at random subsets of the data.
2.  Aggregates their "votes" to decide the final gender.
3.  Prevents 100% false-certainty by calculating class probabilities.

## Tech Stack

* **Language:** Python 3.x
* **Libraries:** `pandas`, `scikit-learn`
* **Build Tool:** `PyInstaller`

## Usage

### Run from source:
1. Install dependencies:
   ```bash
   pip install pandas scikit-learn
2. Run the script:
   ```bash
   python main.py
  
### Build standalone EXE:
To compile the project into a single executable with its own icon and embedded data:
   ```bash
   python -m PyInstaller --onefile --name "GenderIdentifier" --icon="assets/icon.ico" --add-data "data.csv;." main.py
`Note: Make sure data.csv and assets/icon.ico are in the project directory before building.`
