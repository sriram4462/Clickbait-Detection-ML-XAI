# Clickbait Detection using Machine Learning, Deep Learning and Explainable AI

**Sriram Chakaravarthy M | MSc Data Science and Computational Intelligence | Coventry University, UK (2026)**

## Project overview
This portfolio revision of my MSc dissertation investigates the automated classification of clickbait and factual-style headlines. It demonstrates end-to-end data cleaning, exploratory analysis, NLP, classical machine learning, deep learning, evaluation and explainable AI. The objective is to compare model configurations under a leakage-aware evaluation protocol and examine the features driving predictions.

## Dataset and data quality
Source: [rkotari/clickbait](https://huggingface.co/datasets/rkotari/clickbait). The notebook reads the original Parquet splits using Pandas and PyArrow. The original data comprises 3,437 labelled headlines (1,641 clickbait, 1,796 factual). The revised analysis removes normalized exact duplicates and cross-split overlaps while preserving the provided splits.

| Split | Original | Within-split duplicates | Cross-split overlaps removed | Retained |
|---|---:|---:|---:|---:|
| Training | 2,749 | 121 | 0 | 2,628 |
| Validation | 344 | 4 | 18 | 322 |
| Test | 344 | 2 | 14 | 328 |
| **Total** | **3,437** | **127** | **32** | **3,278** |

No empty normalized headlines or conflicting duplicate labels were reported. The final test dataset contains 159 factual and 169 clickbait headlines.

## Exploratory data analysis
On the cleaned training set, clickbait headlines averaged 12.47 words (1,254 examples), compared with 9.34 words for factual headlines (1,374 examples). Visualisations explore class distribution, headline length and frequent terms. These findings are associations within this dataset.

## Methodology
- Normalise text and remove English stopwords; encode factual=0 and clickbait=1.
- Fit TF-IDF only on training data using scikit-learn pipelines (up to 5,000 unigram and bigram features).
- Compare Logistic Regression, SVM, Random Forest and tuned Random Forest. Tune the forest through stratified three-fold cross-validation using training data only.
- Fit the neural tokenizer only on training text and train CNN/LSTM using validation-loss early stopping.
- Evaluate fixed configurations with accuracy, class-positive precision, recall, F1, ROC-AUC and average precision.
- Interpret the Logistic Regression model using coefficients, LIME and SHAP; use the training split as SHAP background and validation examples for explanations.

## Results from the completed portfolio run

Held-out test set: **328 headlines**. Percentages below are rounded from the executed notebook's saved outputs. Precision, recall and F1 refer to clickbait as the positive class.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 98.78% | 98.82% | 98.82% | 98.82% | 0.9996 | 0.9997 |
| SVM | 99.70% | 100.00% | 99.41% | 99.70% | 0.9999 | 0.9999 |
| Random Forest | 98.78% | 98.82% | 98.82% | 98.82% | 0.9993 | 0.9994 |
| Tuned Random Forest | 99.09% | 98.82% | 99.41% | 99.12% | 0.9993 | 0.9993 |
| CNN | 98.78% | 99.40% | 98.22% | 98.81% | 0.9995 | 0.9995 |
| LSTM | 98.78% | 98.82% | 98.82% | 98.82% | 0.9938 | 0.9966 |

SVM had the highest observed test accuracy (327/328 correct). LSTM had the highest validation F1 (99.15%) and validation accuracy (99.07%). Test results are descriptive, not used to select hyperparameters; highest observed test score is not evidence of superiority on unseen real-world data.

The notebook also contains confusion matrices, learning curves, ROC/precision-recall curves, coefficient plots, LIME and SHAP visualisations.

## Reproducibility and repository structure
- Clickbait_Portfolio.ipynb: documented notebook with saved experiment outputs.
- requirements.txt: recorded versions of direct dependencies (PyArrow version unrecorded).
- README.md: this documentation.
- results/: generated during execution (CSV metrics and plots).

Run in Google Colab: upload the notebook, run the installation cell if needed, restart the session, then run subsequent code cells sequentially. Do not re-run the installation cell after restarting unless required. For a local environment, use a compatible Python installation and install the requirements file; compatibility outside the recorded Colab environment has not been tested.

Recorded successful environment: Python 3.13.18, NumPy 2.4.6, Pandas 2.2.3, scikit-learn 1.6.1, TensorFlow 2.22.0, NLTK 3.10.4, SHAP 0.54.1, LIME 0.2.0.1, Seaborn 0.13.2 and Matplotlib 3.10.0. The Hugging Face datasets package was installed but is no longer required. The final notebook updates setup and documentation; the saved analytical outputs are from the user's completed run, not from an independent reproduction. A fully resolved dependency lockfile and immutable dataset revision were not captured.

## Limitations
This relatively small dataset may contain near-duplicates or repeated templates despite exact normalized deduplication. Independent external validation is needed. A factual-style headline label does not guarantee truth. SHAP and LIME explain model associations, not causal relationships. Numerical reproducibility across runtimes is not guaranteed. Original dissertation results should not be directly compared because the preprocessing and splitting protocol changed.

## Skills demonstrated
Python | Pandas | Data Cleaning | Exploratory Data Analysis | Data Visualisation | NLP | TF-IDF | Scikit-learn | TensorFlow | Model Evaluation | Explainable AI

## Academic provenance
Portfolio revision of the MSc dissertation, **Detecting Clickbait Headlines Using Machine Learning and Deep Learning with Explainable AI**, Coventry University. The original dissertation submission is preserved separately. No raw dataset is included. Public sharing is subject to university rules, dataset permissions and applicable third-party licences.
