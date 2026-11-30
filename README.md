# Star Classification

Classifies 240 stars into 6 types (Brown Dwarf to Hypergiant).

## Method

- Baseline: hand-written rules on temperature + luminosity (71.2% accuracy)
- Models: Decision Tree, KNN, Random Forest
- Features: log-transformed luminosity and radius, four feature sets
- Evaluation: 5-fold cross-validation plus a stratified 80/20 test split

## Results (5-fold CV accuracy)

| Features | Decision Tree | KNN | Random Forest |
|---|---|---|---|
| temp + lum | 0.721 | 0.604 | 0.729 |
| temp + log_lum | 0.771 | 0.783 | 0.804 |
| temp + log_lum + mv | 0.992 | 0.871 | 0.967 |
| all numeric | 0.983 | 0.975 | 0.996 |

## Findings

- Feature choice mattered far more than model choice. Adding Mv or radius gained about 20-25 points.
- Temperature + luminosity confuse neighbouring classes, mainly Supergiant vs. Hypergiant.
- Top features with all numeric inputs: Mv (0.41) and radius (0.39).

## Limitations

Only 240 rows and a 48-star test set, so differences of 1-2 points are within noise.

## Run

```
pip install pandas numpy matplotlib scikit-learn
python starclassificationmachine.py
```

Keep `star classification csv.csv` in the same folder. Close each plot window to continue.
