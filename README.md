# ML-Projects

Classical machine learning, worked end to end.

Two self-contained projects, each built around the fundamentals rather than around a
framework: linear and logistic models, tree ensembles, feature engineering, and the
evaluation choices that decide whether a number means anything. No deep learning
architectures, no pretrained models — the interesting problem in both is the data and the
metric, not the model class.

Each project has its own README with the full data dictionary, setup steps and results.

---

## [New York City Taxi Trip Duration](./New%20York%20City%20Taxi%20Trip%20Duration)

*Regression · Feature engineering · Geospatial data*

Predicting trip duration from the [Kaggle NYC Taxi](https://www.kaggle.com/competitions/nyc-taxi-trip-duration)
dataset (1M+ trips, 2016). The premise is that **feature engineering, not model selection,
is where the accuracy is** — so the modelling stays deliberately plain and the work goes
into the inputs.

Ten raw columns become 55 features by joining five external sources: NYC DOT traffic volume
counts, 2016 weather, borough boundaries, public holidays, and a **local OSRM routing server
run in Docker** against OpenStreetMap data, which turns two coordinate pairs into real road
distance and travel time instead of straight-line distance.

**Ridge Regression** reaches RMSE 0.397 and R² 71.6% on 224,734 held-out trips, with train
and test scores within 0.003 RMSE of each other — the feature set generalised rather than
memorised.

Concepts: ridge regression and L2 regularisation · polynomial features · cyclical encoding of
time · target log-transformation · geospatial joins · train/validation/test discipline.

---

## [Credit Card Fraud Detection](./Credit%20Card%20Fraud%20Detection)

*Binary classification · Severe class imbalance · Model benchmarking*

Detecting fraud in the [ULB credit card dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud),
where **fewer than 0.2% of transactions are fraudulent**. At that ratio a model that predicts
"legitimate" every time is 99.8% accurate and completely useless, which is the whole point of
the exercise: accuracy is the wrong metric, and precision/recall trade-offs decide everything.

The comparison is deliberately narrow — one dataset, minimal feature engineering, many models
— so that what is being measured is the *handling of imbalance* rather than a better feature
set. It favours **algorithmic** solutions over data-level ones: **Focal Loss** in
PyTorch (torchvision's implementation) and class weighting, rather than SMOTE or undersampling.

Benchmarked across logistic regression (plain, and two focal-loss variants), k-nearest neighbours, decision
trees, random forests, AdaBoost and XGBoost, and a voting ensemble.
Every run is saved with its metrics so the comparison is reproducible rather than remembered.

Concepts: logistic regression · the imbalanced-data metric problem · focal loss and class
weighting · bagging vs boosting · ensemble voting · PCA-anonymised features · threshold
selection.

---

## Layout

Both projects follow the same shape: data and source separated, training scripts one per
model family, experiments saved with their metrics, and a written report alongside the code.

```
<project>/
├── data/ or Data_*/     raw and external inputs
├── models/              one training script per model family
├── src/ or *.py         shared utilities, feature engineering, paths
├── notebooks/ or EDA/   exploratory analysis
├── reports/             figures and the written report
├── main.py              entry point
└── requirements.txt
```

Datasets are not committed. Each project's README lists its sources and where to put them.

## License

MIT — see [LICENSE](./LICENSE).
