# Water Potability — SVM + Streamlit

This project trains an SVM classifier on `water_potability.csv` and provides a Streamlit app to interactively predict whether water is potable.

Quick start

1. Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
C:\Users\Mayez-Pc\Desktop\HydroGreen\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Train the SVM model:

```powershell
python src/train_svm.py
```

This will create `models/svm_pipeline.joblib`.

4. Run the Streamlit app:

```powershell
streamlit run streamlit_app.py
```

Notes
- The dataset `water_potability.csv` should be in the project root.
- The training script does a median imputation + scaling and a GridSearchCV over SVM hyperparameters.
