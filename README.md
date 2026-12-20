# Principal Component Analysis (PCA) on the Breast Cancer Dataset

Reduce the 30 measurements of the Wisconsin Diagnostic Breast Cancer dataset to **2 principal components** with PCA (scikit-learn) and plot the tumours in 2D, coloured by diagnosis.

## Results

| Item | Value |
|---|---|
| Original features | 30 |
| Components kept | 2 |
| Explained variance (notebook output) | PC1 = 13.305, PC2 = 5.701 |
| Share of total variance | PC1 44.3%, PC2 19.0%, **together 63.2%** |

Of the 30 standardised features' total variance (30.0), the two components keep 63.2%, so 36.8% is thrown away. The 2D plot still separates the two diagnoses well: malignant tumours sit mostly on the right (PC1 average +3.7) and benign ones on the left (average −2.2).

What the components mean:

- **PC1** is a "tumour size and shape" axis. It is driven by concave points, concavity, compactness and perimeter, all of which are larger in malignant tumours.
- **PC2** is mostly fractal dimension (the roughness of the outline).

How many components are enough? (extra analysis)

| Variance kept | Components needed |
|---|---|
| 80% | 5 |
| 90% | 7 |
| 95% | 10 |
| 99% | 17 |

A logistic regression built on only 2 components reaches 95.8% accuracy in 5-fold cross-validation, against 97.9% with all 30 features and 98.1% with 10 components. So 2 components are good for visualisation but give up a little accuracy; 10 components compress the data by two thirds with no loss.

The component interpretation, the variance table and the accuracy comparison are extra checks I computed by re-running the notebook's code; the notebook shows the explained variance and the scatter plot only.

## Dataset

scikit-learn's built-in Wisconsin Diagnostic Breast Cancer dataset (`load_breast_cancer()`): 569 tumours, 30 numeric features (the mean, standard error and worst value of 10 nucleus measurements), no missing values, no download needed. Target: `0` = malignant (212), `1` = benign (357).

## Approach

1. Load the dataset into a DataFrame (30 columns).
2. Standardise every feature with `StandardScaler`.
3. Fit `PCA(n_components=2)` and transform the data.
4. Inspect `explained_variance_`.
5. Scatter-plot the two components, coloured by the target.

Why standardise first: PCA looks for directions of maximum variance, so features with big numbers would dominate. Without scaling, PC1 alone would hold 98.2% of the variance, simply because `mean area` and `worst area` are measured in the hundreds and thousands.

## Getting started

```bash
git clone https://github.com/<your-username>/breast-cancer-pca.git
cd breast-cancer-pca
pip install -r requirements.txt
jupyter notebook "Machine_learning12(PCA).ipynb"
```

## Project structure

```
.
├── Machine_learning12(PCA).ipynb
├── Project_Report.pdf
├── assets/
│   ├── pca_scatter.png
│   └── variance_and_accuracy.png
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Known issues in the original notebook

- Only the raw variance is printed; the **explained variance ratio** (44.3% and 19.0%) is more informative and is missing, as is any scree plot to choose the number of components.
- The scatter plot's colour bar says only "target" without saying that 0 is malignant and 1 is benign.
- The notebook never checks how much information 2 components lose.
- The scaler is fitted on the whole dataset; that is fine for visualisation, but for a prediction model it must be fitted on training data only (use a `Pipeline`).
- Unused imports (`LogisticRegression`, `train_test_split`, metrics).

## Limitations

- PCA is linear and unsupervised: it keeps the directions of largest variance, which are not necessarily the most useful for classification.
- Components are mixtures of all features, so they are harder to explain than the original measurements.
- 63.2% of the variance is retained, so the 2D plot is a partial picture.

## Tech stack

Python · pandas · NumPy · scikit-learn · seaborn · matplotlib · Jupyter / Google Colab

## License

MIT, see [LICENSE](LICENSE).
