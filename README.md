# SVR Preprocessing, Model Persistence and Deployment

**Comparative Analysis of Manual and Pipeline-Based Preprocessing, Target Scaling, Model Persistence and Deployment in Support Vector Regression**

*An Empirical Study of Predictive Performance, Deployment Complexity and Computational Reproducibility Using Scikit-learn.*

**Author:** Gobi Krishnan | **Study completed:** December 2026 | **Context:** Hope AI regression learning exercise

## Purpose

Can a persisted model accept raw user input and automatically apply the preprocessing used during training? This project compares the tutor-inspired manual workflow with an encapsulated scikit-learn Pipeline, using the same insurance dataset and RBF Support Vector Regression algorithm.

## Hope AI Coursework Context

This project follows the regression module's advanced deployment lessons:

- Advanced Technique — How to handle preprocessed input and output during deployment
- Hands-on — To handle preprocessed input deployment phase
- Hands-on — Preprocessed input and output

The manual implementations reproduce the tutor-inspired workflow. Pipeline encapsulation, controlled reproducibility checks and the local Streamlit application are extensions of the coursework.

## Project Objectives

- Reproduce the manual preprocessing and deployment methodology introduced during the Hope AI regression lessons.
- Compare manual preprocessing with scikit-learn `Pipeline`, `ColumnTransformer` and `TransformedTargetRegressor`.
- Compare scaling both X and y against scaling X only using the same SVR configuration.
- Save and restore trained estimators and preprocessing components; accept raw input during independent deployment.
- Verify predictive equivalence, artefact size and reproducibility from fresh Jupyter kernels.
- Extend the deployment exercise into a local interactive Streamlit application with the same saved models.

## Notebooks

| Scenario | Training | Independent deployment |
|---|---|---|
| Manual A — X and y scaled | [01_Manual_SVR_XY_Scaled.ipynb](01_Manual_SVR_XY_Scaled.ipynb) | [01_Deploy_Manual_SVR_A.ipynb](Deployment/01_Deploy_Manual_SVR_A.ipynb) |
| Manual B — X scaled only | [02_Manual_SVR_X_Scaled.ipynb](02_Manual_SVR_X_Scaled.ipynb) | [02_Deploy_Manual_SVR_B.ipynb](Deployment/02_Deploy_Manual_SVR_B.ipynb) |
| Pipeline A — X and y scaled | [03_Pipeline_SVR_XY_Scaled.ipynb](03_Pipeline_SVR_XY_Scaled.ipynb) | [03_Deploy_Pipeline_SVR_A.ipynb](Deployment/03_Deploy_Pipeline_SVR_A.ipynb) |
| Pipeline B — X scaled only | [04_Pipeline_SVR_X_Scaled.ipynb](04_Pipeline_SVR_X_Scaled.ipynb) | [04_Deploy_Pipeline_SVR_B.ipynb](Deployment/04_Deploy_Pipeline_SVR_B.ipynb) |

## Experimental Design

| Method | Scenario A: X and y scaled | Scenario B: only X scaled |
|---|---|---|
| Manual | `pd.get_dummies` → X scaler → SVR trained on scaled y → inverse y | `pd.get_dummies` → X scaler → SVR trained on raw y |
| Pipeline | `ColumnTransformer` → `StandardScaler` → SVR, wrapped in `TransformedTargetRegressor` | `ColumnTransformer` → `StandardScaler` → SVR |

- Dataset: `insurance_pre.csv`, 1,338 rows; raw features: age, sex, bmi, children, smoker; target: charges.
- Train/test: 936/402 rows; `test_size=0.30`, `random_state=0`.
- Encoded order: age, bmi, children, sex_male, smoker_yes.
- RBF SVR: `C=1.0`, `epsilon=0.1`, `gamma="scale"`. All five encoded X columns are standardised; all scalers are fitted using training data only.
- The manual method encodes before splitting (category vocabulary from the full dataset); the Pipeline learns its encoder from training data. The resulting test encodings were identical here.
- All metrics are in original target units except R² (dimensionless) and MSE (squared target units).

## Results

| Metric | Manual A | Pipeline A | Manual B | Pipeline B |
|---|---:|---:|---:|---:|
| R² | 0.88475 | 0.88475 | -0.08338 | -0.08338 |
| MAE | 2,205.71 | 2,205.71 | 8,665.68 | 8,665.68 |
| MSE | 18,378,892.55 | 18,378,892.55 | 172,766,409.59 | 172,766,409.59 |
| RMSE | 4,287.06 | 4,287.06 | 13,144.06 | 13,144.06 |
| Support vectors | 350 | 350 | 936 | 936 |
| Pickle files | 4 | 1 | 3 | 1 |
| Pickle bytes | 20,293 | 21,485 | 50,291 | 51,102 |

Scenario A reduced RMSE by 67.38% compared with B at the tested settings. Pipeline encapsulation preserved the equivalent manual predictions; it simplified persistence and inference rather than improving accuracy by itself.

## Deployment example

Use locally generated, trusted model files only. From a notebook under `Deployment/`:

```python
import pandas as pd
import pickle

with open("../Saved_Models/SVR_Pipeline_A.pkl", "rb") as file:
    model = pickle.load(file)

user_input = pd.DataFrame([{
    "age": 35,
    "sex": "male",
    "bmi": 27.5,
    "children": 2,
    "smoker": "yes"
}])

prediction = model.predict(user_input)
print(round(prediction.item(), 2))
```

Expected benchmark for A: **22405.26**. Change the filename to `SVR_Pipeline_B.pkl` for B: **9649.23**. The corresponding manual notebooks return the same predictions to two decimal places.

For Scenario A, the fitted target transformer automatically restores the prediction to its original units. For Scenario B, there is no target transformer. Do not fit any preprocessing component during inference.

## Streamlit Application — Practical Extension

Inspired by a recent Hope AI student presentation demonstrating Streamlit, I independently extended this regression deployment exercise into a local interactive web application. The purpose was to understand how a trained machine learning model can move beyond a Jupyter Notebook and accept user input through a user-friendly interface.

The application reuses the four saved SVR implementations rather than training new models. One set of raw user inputs is submitted to Manual A, Pipeline A, Manual B and Pipeline B, enabling a side-by-side comparison of their predictions. The interface also supports inspection of the submitted raw input and its preprocessing stages.

| Aspect | Recorded progress |
|---|---|
| Model integration | All four SVR implementations integrated |
| Model prediction comparison | Ten input cases, 40 predictions; maximum manual-versus-Pipeline difference: A = 5.9117 × 10⁻¹¹, B = 1.819 × 10⁻¹² |
| Application input consistency | 12/12 recorded checks passed at the saved checkpoint |
| Validated checkpoint | `app_v4_input_consistency_validated.py` |
| Deployment status | Local development only; performance-metrics inspection and remaining application acceptance tests pending |

The application is a learning prototype, not a hosted service or an approved insurance calculator. The checkpoint demonstrates model integration and input handling; it is not a claim of complete application acceptance or production readiness.

### Run the local application

The separately configured `ml_streamlit` environment uses Python 3.8.8, scikit-learn 0.24.1, pandas 1.4.4 and Streamlit 1.40.1. The training notebooks retain their original environment.

The selected application checkpoint is published as [app.py](Streamlit_Application/app.py). The companion [00_Validate_Models.py](Streamlit_Application/00_Validate_Models.py) script checks the four saved implementations independently of the web interface, including ten predefined input cases and manual-versus-Pipeline prediction equivalence with an absolute tolerance of `1e-8` (`rtol=0`).

From the repository root, after generating or copying the nine trusted pickle artefacts into `Saved_Models/`, use the following commands:

```cmd
conda activate ml_streamlit
cd Streamlit_Application
python 00_Validate_Models.py
python -m streamlit run app.py
```

The validation command is optional for launching the app, but useful for checking the models first. It prints its results and creates `Multi_Input_Validation_Results.csv` in the application folder. Run the validator from that folder because its relative model path depends on the current working directory. The application itself locates the model directory relative to its Python source file and caches loaded models; it does not train models or require the original dataset during inference.

These commands assume the compatible environment has already been configured. Missing model files must be supplied or regenerated locally before inference; neither script automatically retrains a model. Only load pickle files from a trusted source. The uploaded application and validator source passed syntax review; no additional runtime test was performed during the publication review.

## Reproduce locally

The original Windows CPU environment was Python 3.8.8, scikit-learn 0.24.1, NumPy 1.20.1, pandas 1.2.4, SciPy 1.6.2 and Matplotlib 3.3.4. These are historical versions for reproducibility, not a recommendation for a new production installation.

1. Use a compatible isolated environment and Jupyter Notebook. Ensure the kernel uses that interpreter.
2. Obtain an authorised copy of the original dataset and place it at `Dataset/insurance_pre.csv`. The exact dataset is essential for reproducing the results.
3. Open Jupyter from the project root and run the training notebooks in order, restarting the kernel before each run. Manual notebooks create the saved components and the metrics directory; Pipeline A compares against Manual A, and Pipeline B compares against Manual B and references Pipeline A.
4. Open each independent notebook in `Deployment/`, restart its kernel and run all cells. For prediction alone, the locally generated models and compatible environment are sufficient; no retraining is needed.
5. Compare the metrics and benchmark above, within suitable floating-point tolerances.

### Project Structure (local after training)

```text
svr-preprocessing-deployment/
├── README.md
├── .gitignore
├── 01_Manual_SVR_XY_Scaled.ipynb
├── 02_Manual_SVR_X_Scaled.ipynb
├── 03_Pipeline_SVR_XY_Scaled.ipynb
├── 04_Pipeline_SVR_X_Scaled.ipynb
├── Dataset/
│   └── insurance_pre.csv               # local; rights not verified
├── Saved_Models/                       # generated locally
│   ├── SVR_Manual_A.pkl
│   ├── X_Scaler_A.pkl
│   ├── Y_Scaler_A.pkl
│   ├── Feature_Columns_A.pkl
│   ├── SVR_Manual_B.pkl
│   ├── X_Scaler_B.pkl
│   ├── Feature_Columns_B.pkl
│   ├── SVR_Pipeline_A.pkl
│   ├── SVR_Pipeline_B.pkl
│   └── six metrics/comparison CSV files
├── Deployment/
│   ├── 01_Deploy_Manual_SVR_A.ipynb
│   ├── 02_Deploy_Manual_SVR_B.ipynb
│   ├── 03_Deploy_Pipeline_SVR_A.ipynb
│   └── 04_Deploy_Pipeline_SVR_B.ipynb
└── Streamlit_Application/
    ├── app.py                         # selected validated checkpoint
    ├── 00_Validate_Models.py           # standalone model validation
    └── Multi_Input_Validation_Results.csv  # generated locally by validator
```

The eight notebooks and this README are the primary coursework deliverables; the Streamlit application and standalone validation script are additional practical implementations. The companion technical PDF, if included, is supplementary evidence. Training generates the local `Saved_Models/` directory; the dataset and fitted pickle files are not required in the public repository. Obtain an authorised copy of the dataset before running the notebooks. Only aggregate results should be shared where appropriate.

Suggested `.gitignore` entries before staging files:

```gitignore
Dataset/
*.pkl
*.joblib
.ipynb_checkpoints/
__pycache__/
.env
*.log
Saved_Models/
Streamlit_Application/Multi_Input_Validation_Results.csv
```

Keep test and archive directories outside the repository. Inspect all notebooks and their stored outputs for personal information, data rows, local paths, secrets and access tokens; clear sensitive outputs before committing. Do not upload tutor-provided course materials without permission.

## Verification evidence

| Check | Result |
|---|---|
| A: manual vs Pipeline final prediction, 402 rows | max absolute difference 1.4006218407303095e-10 |
| B: manual vs Pipeline final prediction, 402 rows | max absolute difference 1.8189894035458565e-12 |
| Original vs regenerated predictions for each of four models | exact match, max difference 0.0 |
| Regenerated model/metric artefacts | 15/15 SHA-256 matches |
| Original artefact integrity | 15/15 matched; 144,246 total bytes |
| Final integrity checks | 9/9 passed |
| Independent deployment notebooks | 4/4 passed after correcting Manual B's missing input cell |

The manual tests and Pipeline tests were run in isolated directories; Pipeline tests used existing manual reference artefacts. This was controlled component reproducibility rather than one clean end-to-end run. All figures above are recorded local results, not an additional execution performed while drafting the report.

## Conclusion and scope

Pipeline Scenario A is preferred for this dataset and tested SVR setting because it combines strong holdout performance with one-file deployment. It is not proof that scaling y is always best: scaling changes the effective SVR hyperparameters in target units, and only one split and default configuration were studied. Separate tuning, cross-validation, external validation and deployment benchmarks remain outside scope.

The local Streamlit interface extends the coursework into interactive inference. Its remaining application-level tests are distinct from the completed notebook comparison. This project is educational and does not provide an approved insurance pricing service. Only unpickle trusted artefacts; migration to maintained dependencies needs revalidation.

## Technologies Used

- Python, Jupyter Notebook, NumPy and pandas
- Scikit-learn, StandardScaler, OneHotEncoder, ColumnTransformer and Pipeline
- TransformedTargetRegressor, Support Vector Regression and pickle
- Matplotlib, Streamlit and GitHub version control

## Learning Outcomes

- Understand the distinction between training-time fitting and inference-time transformation.
- Package preprocessing with a trained model instead of manually recreating it at deployment.
- Restore original target units automatically where target scaling is used.
- Compare models fairly under a fixed experimental configuration.
- Verify a clean kernel can recreate model artefacts and predictions.
- Connect persisted models to an interactive local interface and distinguish model validation from application-level validation.

## About Me

**GK — Biomedical Engineer | Machine Learning Enthusiast | Artificial Intelligence Researcher**

Currently developing practical skills in Python, machine learning and AI, with particular interests in ECG signal processing, explainable AI and medical artificial intelligence.

## Acknowledgement

This project was developed as part of my machine learning journey with **[Hope AI](https://www.hopelearning.net/)**. I appreciate the instructors' practical guidance and the deployment exercise that prompted this comparison. The repository documents my own implementation and learning, extending the tutor-inspired workflow with an encapsulated Pipeline and reproducibility checks. I also appreciate the recent student presentation that demonstrated the practical use of Streamlit and inspired me to develop my own interface for this SVR exercise.

## References

- [Scikit-learn 0.24.2: Pipelines and composite estimators](https://scikit-learn.org/0.24/modules/compose.html) (historical API series).
- [Scikit-learn 0.24.2: Model persistence](https://scikit-learn.org/0.24/modules/model_persistence.html).
- Project training/deployment notebooks and the author's recorded verification outputs, December 2026.
