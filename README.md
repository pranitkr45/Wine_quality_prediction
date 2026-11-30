# Wine Quality Prediction

Predicting whether a red wine is **good** (quality >= 6) or **bad** (quality <= 5) from its physicochemical properties. Dataset: [Wine Quality (WineQT) on Kaggle](https://www.kaggle.com/datasets/yasserh/wine-quality-dataset).

## Project structure

```
├── data/raw/WineQT.csv        raw dataset
├── data/processed/            train/test splits (generated, git-ignored)
├── src/
│   ├── config.py              paths, seed, constants
│   ├── data_loader.py         step 1: load + clean
│   ├── eda.py                 step 2: exploratory plots
│   ├── preprocessing.py       step 3: binary target, split, scaling
│   ├── train.py               step 4: cross-validation + tuning
│   ├── evaluate.py            step 5: metrics and plots
│   └── predict.py             step 6: predict on a new wine
├── models/                    saved model + scaler
├── reports/figures/           all plots
├── reports/*.csv              metric tables
└── main.py                    runs the whole pipeline
```

## Run it

```bash
pip install -r requirements.txt
python main.py            # full pipeline
python -m src.predict     # predict on an example wine
```

## What I did

1. **Load and clean.** Dropped the `Id` column. After that, 125 rows turned out to be exact duplicates, so I removed them. Leaving them in puts copies of the same wine in both train and test, which inflates the score (about 81% accuracy vs about 73% once removed).
2. **EDA.** Quality is imbalanced (mostly 5 and 6). Alcohol (+0.49) and volatile acidity (-0.41) correlate most with quality.
3. **Preprocessing.** Quality turned into good/bad, 80/20 stratified split, scaler fitted on train only.
4. **Training.** Logistic Regression, Random Forest, Gradient Boosting and XGBoost compared with 5-fold CV. Random Forest tuned with a small grid search.
5. **Evaluation.** Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, feature importance.

## Results (test set, 204 wines)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.740 | 0.792 | 0.697 | 0.741 | 0.816 |
| XGBoost | 0.740 | 0.792 | 0.697 | 0.741 | 0.805 |
| Random Forest | 0.735 | 0.784 | 0.697 | 0.738 | 0.806 |
| Gradient Boosting | 0.735 | 0.784 | 0.697 | 0.738 | 0.831 |
| Random Forest (tuned) | 0.725 | 0.762 | 0.706 | 0.733 | 0.811 |

All models land within a couple of points of each other. With only 204 test samples that gap is noise, so I would not claim one model is clearly better. The tuned Random Forest had the best cross-validation score (0.765) and is the one saved to `models/best_model.pkl`.

## Plots

![quality](reports/figures/01_quality_distribution.png)
![correlation](reports/figures/04_correlation_heatmap.png)
![boxplots](reports/figures/03_boxplots_by_quality.png)
![models](reports/figures/06_model_comparison.png)
![roc](reports/figures/08_roc_curves.png)
![confusion](reports/figures/07_confusion_matrix.png)
![importance](reports/figures/09_feature_importance.png)

## Takeaways

- Alcohol, sulphates, volatile acidity and total sulfur dioxide drive the predictions.
- Around 73-75% accuracy seems to be the ceiling for this small dataset with these features. Quality scores are subjective, so some noise is built in.

## Possible next steps

- Try multi-class prediction (3-8) or regression
- Handle outliers (chlorides, sulphates, sulfur dioxide)
- Add feature engineering and SHAP explanations
