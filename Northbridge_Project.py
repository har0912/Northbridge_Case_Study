import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, confusion_matrix, recall_score, precision_score,
    roc_auc_score, roc_curve, log_loss
)


# Load the Northbridge listings data.
data = pd.read_csv("Northbridge_Home_Listings_Synthetic.csv")

print("DATA INFORMATION")
print(data.head())
print("Dataset shape:", data.shape)
print("Missing values:")
print(data.isnull().sum())
print("Summary statistics:")
print(data.describe())

print("\nUNDER CONTRACT WITHIN 30 DAYS")
print(data["UnderContract30"].value_counts())
print("Class proportions:")
print(data["UnderContract30"].value_counts(normalize=True).round(3))


# Part 1: explore the sale price and 30-day contract outcome.

plt.hist(data["SalePrice_USD"], bins=25)
plt.xlabel("Sale Price ($)")
plt.ylabel("Frequency")
plt.title("Figure 1: Distribution of Sale Prices")
plt.tight_layout()
plt.show()

plt.scatter(data["LivingArea_sqft"], data["SalePrice_USD"])
plt.xlabel("Living Area (sqft)")
plt.ylabel("Sale Price ($)")
plt.title("Figure 2: Sale Price vs Living Area")
plt.tight_layout()
plt.show()

plt.scatter(data["AskingPrice_USD"], data["SalePrice_USD"])
plt.xlabel("Asking Price ($)")
plt.ylabel("Sale Price ($)")
plt.title("Figure 3: Sale Price vs Asking Price")
plt.tight_layout()
plt.show()

plt.scatter(data["OverallQuality"], data["SalePrice_USD"])
plt.xlabel("Overall Quality")
plt.ylabel("Sale Price ($)")
plt.title("Figure 4: Sale Price vs Overall Quality")
plt.tight_layout()
plt.show()

# The mean of this 0/1 column is the share of listings under contract within 30 days.
data["Contract30"] = (data["UnderContract30"] == "Yes").astype(int)
month_rate = data.groupby("ListingMonth")["Contract30"].mean()
print("\nSHARE UNDER CONTRACT IN 30 DAYS BY LISTING MONTH")
print(month_rate.round(2))

month_rate.plot(kind="bar")
plt.xlabel("Listing Month")
plt.ylabel("Share Under Contract in 30 Days")
plt.title("Figure 5: 30-Day Contract Rate by Listing Month")
plt.tight_layout()
plt.show()

bands = pd.cut(
    data["MarketInventory_months"],
    [0, 3, 3.5, 4, 4.5, 10],
    labels=["<=3", "3-3.5", "3.5-4", "4-4.5", ">4.5"]
)
inventory_rate = data.groupby(bands, observed=True)["Contract30"].mean()
print("\nSHARE UNDER CONTRACT IN 30 DAYS BY MARKET INVENTORY")
print(inventory_rate.round(2))

inventory_rate.plot(kind="bar")
plt.xlabel("Market Inventory (months of supply)")
plt.ylabel("Share Under Contract in 30 Days")
plt.title("Figure 6: 30-Day Contract Rate by Market Inventory")
plt.tight_layout()
plt.show()

print("\nCORRELATION MATRIX")
numeric_data = data.drop(
    columns=["ListingDate", "Neighborhood", "HomeStyle", "UnderContract30"],
    errors="ignore"
)
correlation_matrix = numeric_data.corr()
print(correlation_matrix.round(3))

print("\nCORRELATIONS WITH SALE PRICE")
print(correlation_matrix["SalePrice_USD"].sort_values(ascending=False).round(3))

print("\nHIGH CORRELATIONS AMONG NUMERIC PREDICTORS")
predictor_correlations = correlation_matrix.drop(
    index=["SalePrice_USD", "Contract30"], errors="ignore"
).drop(columns=["SalePrice_USD", "Contract30"], errors="ignore")
correlation_pairs = []
for i in range(len(predictor_correlations.columns)):
    for j in range(i + 1, len(predictor_correlations.columns)):
        first = predictor_correlations.columns[i]
        second = predictor_correlations.columns[j]
        value = predictor_correlations.iloc[i, j]
        if abs(value) >= 0.60:
            correlation_pairs.append((first, second, value))
print(pd.DataFrame(
    correlation_pairs,
    columns=["Predictor 1", "Predictor 2", "Correlation"]
).round(3).to_string(index=False))


# Part 2: create the same training, validation, and test rows for both tasks.

X_raw = data.drop(columns=[
    "ListingDate", "SalePrice_USD", "UnderContract30", "Contract30"
])
y_reg = data["SalePrice_USD"].astype(float)
y_class = data["UnderContract30"].astype(str)

train_validation_index, test_index = train_test_split(
    data.index,
    test_size=0.20,
    random_state=1,
    stratify=y_class
)

train_index, validation_index = train_test_split(
    train_validation_index,
    test_size=0.25,
    random_state=1,
    stratify=y_class.loc[train_validation_index]
)

X_train_raw = X_raw.loc[train_index]
X_validation_raw = X_raw.loc[validation_index]
X_test_raw = X_raw.loc[test_index]

# Dummy variables are created from the training data and aligned to the other sets.
Xtr = pd.get_dummies(X_train_raw, drop_first=True, dtype=float)
Xval = pd.get_dummies(X_validation_raw, drop_first=True, dtype=float)
Xtest = pd.get_dummies(X_test_raw, drop_first=True, dtype=float)

Xval = Xval.reindex(columns=Xtr.columns, fill_value=0)
Xtest = Xtest.reindex(columns=Xtr.columns, fill_value=0)

# Keep separate response variables for the two prediction tasks.
yregtr = y_reg.loc[train_index]
yregval = y_reg.loc[validation_index]
yregtest = y_reg.loc[test_index]

yclasstr = y_class.loc[train_index]
yclassval = y_class.loc[validation_index]
yclasstest = y_class.loc[test_index]

print("\nDATA SPLIT")
print("Training:", len(train_index))
print("Validation:", len(validation_index))
print("Test:", len(test_index))
print("Encoded predictor columns:", Xtr.shape[1])
print("Training class counts:")
print(yclasstr.value_counts())
print("Validation class counts:")
print(yclassval.value_counts())
print("Test class counts:")
print(yclasstest.value_counts())

print("\nFEATURES AVAILABLE AT LISTING")
print(list(Xtr.columns))
print("ListingDate was excluded because ListingMonth is already available.")
print("SalePrice_USD and UnderContract30 were excluded from the predictors because they are the outcomes.")
print("AskingPrice_USD is retained because it is available when the home is listed.")


# Part 2: select features using backward selection and Lasso.

print("\nPART 2.1: REGRESSION BACKWARD SELECTION")
current_predictors = Xtr.columns.tolist()
regression_backward_rows = []

while len(current_predictors) > 0:
    candidate_model = LinearRegression()
    candidate_model.fit(Xtr[current_predictors], yregtr)
    training_prediction = candidate_model.predict(Xtr[current_predictors])
    training_rss = np.sum((yregtr.to_numpy() - training_prediction) ** 2)
    validation_prediction = candidate_model.predict(Xval[current_predictors])
    validation_mse = mean_squared_error(yregval, validation_prediction)

    regression_backward_rows.append({
        "Number of predictors": len(current_predictors),
        "Predictors": current_predictors.copy(),
        "Training RSS": training_rss,
        "Validation MSE": validation_mse,
        "Validation RMSE": np.sqrt(validation_mse),
        "Model": candidate_model
    })

    if len(current_predictors) == 1:
        break

    # This calculates the same training-RSS increase as fitting every possible one-variable removal.
    design_matrix = np.column_stack([
        np.ones(len(Xtr)),
        Xtr[current_predictors].to_numpy(dtype=float)
    ])
    coefficients = np.linalg.lstsq(
        design_matrix, yregtr.to_numpy(), rcond=None
    )[0]
    inverse_cross_product = np.linalg.pinv(design_matrix.T @ design_matrix)
    removal_costs = []

    for j in range(1, len(coefficients)):
        denominator = inverse_cross_product[j, j]
        if denominator <= 0:
            removal_costs.append(np.inf)
        else:
            removal_costs.append(coefficients[j] ** 2 / denominator)

    remove_index = int(np.argmin(removal_costs))
    current_predictors.pop(remove_index)

regression_backward_table = pd.DataFrame(regression_backward_rows)
best_backward_regression = regression_backward_table.loc[
    regression_backward_table["Validation RMSE"].idxmin()
]
backward_regression_predictors = best_backward_regression["Predictors"]
backward_regression_model = best_backward_regression["Model"]

print("Selected number of predictors:", len(backward_regression_predictors))
print("Selected predictors:", backward_regression_predictors)
print("Validation RMSE:", round(best_backward_regression["Validation RMSE"], 2))

plt.plot(
    regression_backward_table["Number of predictors"],
    regression_backward_table["Validation RMSE"],
    marker="o"
)
plt.xlabel("Number of Predictors")
plt.ylabel("Validation RMSE")
plt.title("Figure 7: Regression Backward Selection")
plt.tight_layout()
plt.show()

print("\nPART 2.1: REGRESSION LASSO")
lasso_grid = np.logspace(-2, 3.5, 45)
lasso_models = []
lasso_errors = []
lasso_coefficients = []

for alpha in lasso_grid:
    model = make_pipeline(
        StandardScaler(),
        Lasso(alpha=alpha, max_iter=200000, tol=1e-5)
    )
    model.fit(Xtr, yregtr)
    prediction = model.predict(Xval)
    lasso_models.append(model)
    lasso_errors.append(mean_squared_error(yregval, prediction))
    lasso_coefficients.append(model.named_steps["lasso"].coef_)

lasso_index = int(np.argmin(lasso_errors))
lasso_alpha = lasso_grid[lasso_index]
lasso_model = lasso_models[lasso_index]
lasso_coefficient_table = pd.Series(lasso_coefficients[lasso_index], index=Xtr.columns)

print("Selected alpha:", lasso_alpha)
print("Validation MSE:", lasso_errors[lasso_index])
print("Validation RMSE:", np.sqrt(lasso_errors[lasso_index]))
print("Number retained:", int((lasso_coefficient_table != 0).sum()))
print("Retained predictors:")
print(lasso_coefficient_table[lasso_coefficient_table != 0].round(2))
print("Predictors set to zero:")
print(lasso_coefficient_table[lasso_coefficient_table == 0].index.tolist())

plt.semilogx(lasso_grid, np.sqrt(lasso_errors), marker="o")
plt.axvline(lasso_alpha, linestyle="--")
plt.xlabel("Lasso alpha")
plt.ylabel("Validation RMSE")
plt.title("Figure 8: Lasso Validation Error")
plt.tight_layout()
plt.show()

plt.semilogx(lasso_grid, lasso_coefficients)
plt.xlabel("Lasso alpha")
plt.ylabel("Standardized Coefficients")
plt.title("Figure 9: Lasso Coefficient Paths")
plt.tight_layout()
plt.show()

print("\nPART 2.1: CLASSIFICATION BACKWARD SELECTION")

def probability_for_class(model, predictors, class_name):
    probabilities = model.predict_proba(predictors)
    class_names = list(model.classes_)
    class_index = class_names.index(class_name)
    return probabilities[:, class_index]


def make_logistic_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=100.0, solver="lbfgs", max_iter=5000, tol=1e-6)
    )

current_predictors = Xtr.columns.tolist()
classification_backward_rows = []

while len(current_predictors) > 0:
    candidate_model = make_logistic_model()
    candidate_model.fit(Xtr[current_predictors], yclasstr)

    training_probabilities = candidate_model.predict_proba(Xtr[current_predictors])
    training_loss = log_loss(
        yclasstr,
        training_probabilities,
        labels=candidate_model.classes_
    )
    validation_probabilities = candidate_model.predict_proba(Xval[current_predictors])
    validation_loss = log_loss(
        yclassval,
        validation_probabilities,
        labels=candidate_model.classes_
    )

    classification_backward_rows.append({
        "Number of predictors": len(current_predictors),
        "Predictors": current_predictors.copy(),
        "Training Log Loss": training_loss,
        "Validation Log Loss": validation_loss,
        "Model": candidate_model
    })

    if len(current_predictors) == 1:
        break

    # Remove the predictor with the smallest absolute standardized logistic coefficient.
    coefficients = candidate_model.named_steps["logisticregression"].coef_[0]
    remove_index = int(np.argmin(np.abs(coefficients)))
    current_predictors.pop(remove_index)

classification_backward_table = pd.DataFrame(classification_backward_rows)
best_backward_classification = classification_backward_table.loc[
    classification_backward_table["Validation Log Loss"].idxmin()
]
backward_classification_predictors = best_backward_classification["Predictors"]
backward_classification_model = best_backward_classification["Model"]

print("Selected number of predictors:", len(backward_classification_predictors))
print("Selected predictors:", backward_classification_predictors)
print("Validation Log Loss:", round(best_backward_classification["Validation Log Loss"], 4))

plt.plot(
    classification_backward_table["Number of predictors"],
    classification_backward_table["Validation Log Loss"],
    marker="o"
)
plt.xlabel("Number of Predictors")
plt.ylabel("Validation Log Loss")
plt.title("Figure 10: Classification Backward Selection")
plt.tight_layout()
plt.show()

# Part 3: compare regression models using the same training and validation rows.

print("\nPART 3: REGRESSION MODEL COMPARISON")

def regression_metrics(actual, predicted):
    predicted = np.asarray(predicted).ravel()
    return {
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAE": mean_absolute_error(actual, predicted),
        "R-squared": r2_score(actual, predicted)
    }

regression_models = {}
regression_results = []

# Mean-only benchmark.
mean_prediction = np.repeat(yregtr.mean(), len(yregval))
regression_results.append({
    "Model": "Mean-only benchmark",
    "Setting": "Training mean",
    "Training RMSE": np.sqrt(mean_squared_error(
        yregtr, np.repeat(yregtr.mean(), len(yregtr))
    )),
    **regression_metrics(yregval, mean_prediction)
})

# Full ordinary least squares model.
ols_model = LinearRegression()
ols_model.fit(Xtr, yregtr)
ols_prediction = ols_model.predict(Xval)
regression_models["Full OLS"] = (ols_model, Xtr.columns.tolist())
regression_results.append({
    "Model": "Full OLS",
    "Setting": Xtr.shape[1],
    "Training RMSE": np.sqrt(mean_squared_error(yregtr, ols_model.predict(Xtr))),
    **regression_metrics(yregval, ols_prediction)
})

# Backward-selected OLS model from Part 2.
backward_prediction = backward_regression_model.predict(Xval[backward_regression_predictors])
regression_models["Backward-selected OLS"] = (
    backward_regression_model, backward_regression_predictors
)
regression_results.append({
    "Model": "Backward-selected OLS",
    "Setting": len(backward_regression_predictors),
    "Training RMSE": np.sqrt(mean_squared_error(
        yregtr,
        backward_regression_model.predict(Xtr[backward_regression_predictors])
    )),
    **regression_metrics(yregval, backward_prediction)
})

# Ridge regression uses standardized predictors.
ridge_grid = np.logspace(-3, 4, 36)
ridge_models = []
ridge_errors = []
for alpha in ridge_grid:
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(Xtr, yregtr)
    prediction = model.predict(Xval)
    ridge_models.append(model)
    ridge_errors.append(np.sqrt(mean_squared_error(yregval, prediction)))
ridge_index = int(np.argmin(ridge_errors))
ridge_alpha = ridge_grid[ridge_index]
ridge_model = ridge_models[ridge_index]
ridge_prediction = ridge_model.predict(Xval)
regression_models["Ridge"] = (ridge_model, Xtr.columns.tolist())
regression_results.append({
    "Model": "Ridge",
    "Setting": ridge_alpha,
    "Training RMSE": np.sqrt(mean_squared_error(yregtr, ridge_model.predict(Xtr))),
    **regression_metrics(yregval, ridge_prediction)
})
print("Ridge selected alpha:", ridge_alpha)

# Lasso regression uses the same predictors as full OLS.
lasso_prediction = lasso_model.predict(Xval)
regression_models["Lasso"] = (lasso_model, Xtr.columns.tolist())
regression_results.append({
    "Model": "Lasso",
    "Setting": lasso_alpha,
    "Training RMSE": np.sqrt(mean_squared_error(yregtr, lasso_model.predict(Xtr))),
    **regression_metrics(yregval, lasso_prediction)
})

# PCR and PLS use components made from the same initial predictors.
component_counts = list(range(1, min(Xtr.shape[1], 20) + 1))
pcr_models = []
pcr_errors = []
pls_models = []
pls_errors = []

for components in component_counts:
    pcr_model = make_pipeline(
        StandardScaler(),
        PCA(n_components=components),
        LinearRegression()
    )
    pcr_model.fit(Xtr, yregtr)
    pcr_prediction = pcr_model.predict(Xval)
    pcr_models.append(pcr_model)
    pcr_errors.append(np.sqrt(mean_squared_error(yregval, pcr_prediction)))

    pls_model = make_pipeline(
        StandardScaler(),
        PLSRegression(n_components=components, scale=False, max_iter=1000)
    )
    pls_model.fit(Xtr, yregtr)
    pls_prediction = pls_model.predict(Xval).ravel()
    pls_models.append(pls_model)
    pls_errors.append(np.sqrt(mean_squared_error(yregval, pls_prediction)))

pcr_index = int(np.argmin(pcr_errors))
pcr_components = component_counts[pcr_index]
pcr_model = pcr_models[pcr_index]
pcr_prediction = pcr_model.predict(Xval)
regression_models["PCR"] = (pcr_model, Xtr.columns.tolist())
regression_results.append({
    "Model": "PCR",
    "Setting": pcr_components,
    "Training RMSE": np.sqrt(mean_squared_error(yregtr, pcr_model.predict(Xtr))),
    **regression_metrics(yregval, pcr_prediction)
})

pls_index = int(np.argmin(pls_errors))
pls_components = component_counts[pls_index]
pls_model = pls_models[pls_index]
pls_prediction = pls_model.predict(Xval).ravel()
regression_models["PLS"] = (pls_model, Xtr.columns.tolist())
regression_results.append({
    "Model": "PLS",
    "Setting": pls_components,
    "Training RMSE": np.sqrt(mean_squared_error(yregtr, pls_model.predict(Xtr).ravel())),
    **regression_metrics(yregval, pls_prediction)
})

print("PCR selected components:", pcr_components)
print("PLS selected components:", pls_components)

plt.plot(component_counts, pcr_errors, marker="o", label="PCR")
plt.plot(component_counts, pls_errors, marker="o", label="PLS")
plt.xlabel("Number of Components")
plt.ylabel("Validation RMSE")
plt.title("Figure 11: PCR and PLS Validation Error")
plt.legend()
plt.tight_layout()
plt.show()

# Prune a regression tree using candidate alpha values from the training data.
large_regression_tree = DecisionTreeRegressor(random_state=1)
large_regression_tree.fit(Xtr, yregtr)
regression_pruning_path = large_regression_tree.cost_complexity_pruning_path(Xtr, yregtr)
regression_alphas = regression_pruning_path.ccp_alphas
if len(regression_alphas) > 30:
    alpha_positions = np.linspace(0, len(regression_alphas) - 1, 30, dtype=int)
    regression_alphas = regression_alphas[np.unique(alpha_positions)]

regression_tree_models = []
regression_tree_errors = []
regression_tree_rows = []
for alpha in regression_alphas:
    model = DecisionTreeRegressor(ccp_alpha=float(alpha), random_state=1)
    model.fit(Xtr, yregtr)
    prediction = model.predict(Xval)
    error = np.sqrt(mean_squared_error(yregval, prediction))
    regression_tree_models.append(model)
    regression_tree_errors.append(error)
    regression_tree_rows.append({
        "ccp_alpha": alpha,
        "Leaves": model.get_n_leaves(),
        "Validation RMSE": error,
        "Training RMSE": np.sqrt(mean_squared_error(yregtr, model.predict(Xtr)))
    })

regression_tree_table = pd.DataFrame(regression_tree_rows)
regression_tree_index = int(np.argmin(regression_tree_errors))
regression_tree_alpha = regression_alphas[regression_tree_index]
regression_tree_model = regression_tree_models[regression_tree_index]
regression_tree_prediction = regression_tree_model.predict(Xval)
regression_models["Pruned regression tree"] = (
    regression_tree_model, Xtr.columns.tolist()
)
regression_results.append({
    "Model": "Pruned regression tree",
    "Setting": regression_tree_alpha,
    "Training RMSE": np.sqrt(mean_squared_error(yregtr, regression_tree_model.predict(Xtr))),
    **regression_metrics(yregval, regression_tree_prediction)
})
print("Regression tree selected ccp_alpha:", regression_tree_alpha)
print("Regression tree leaves:", regression_tree_model.get_n_leaves())

plt.plot(
    regression_tree_table["Leaves"],
    regression_tree_table["Training RMSE"],
    marker="o",
    label="Training"
)
plt.plot(
    regression_tree_table["Leaves"],
    regression_tree_table["Validation RMSE"],
    marker="o",
    label="Validation"
)
plt.xlabel("Number of Leaves")
plt.ylabel("RMSE")
plt.title("Figure 12: Regression Tree Pruning")
plt.legend()
plt.tight_layout()
plt.show()

# Bagging uses all predictors as candidates at each split.
bagging_regression_model = RandomForestRegressor(
    n_estimators=200,
    max_features=1.0,
    bootstrap=True,
    oob_score=True,
    random_state=1,
    n_jobs=-1
)
bagging_regression_model.fit(Xtr, yregtr)
bagging_regression_prediction = bagging_regression_model.predict(Xval)
regression_models["Bagging"] = (bagging_regression_model, Xtr.columns.tolist())
regression_results.append({
    "Model": "Bagging",
    "Setting": "200 trees; all predictors",
    "Training RMSE": np.sqrt(mean_squared_error(yregtr, bagging_regression_model.predict(Xtr))),
    **regression_metrics(yregval, bagging_regression_prediction)
})
print("Bagging OOB RMSE:", np.sqrt(mean_squared_error(yregtr, bagging_regression_model.oob_prediction_)))

# Compare random forests with different numbers of candidate predictors at each split.
forest_candidate_counts = sorted(set([3, 6, Xtr.shape[1]]))
forest_regression_models = []
forest_regression_errors = []
forest_regression_rows = []
for count in forest_candidate_counts:
    model = RandomForestRegressor(
        n_estimators=200,
        max_features=count,
        bootstrap=True,
        oob_score=True,
        random_state=1,
        n_jobs=-1
    )
    model.fit(Xtr, yregtr)
    prediction = model.predict(Xval)
    error = np.sqrt(mean_squared_error(yregval, prediction))
    forest_regression_models.append(model)
    forest_regression_errors.append(error)
    forest_regression_rows.append({
        "Candidate predictors per split": count,
        "OOB RMSE": np.sqrt(mean_squared_error(yregtr, model.oob_prediction_)),
        "Validation RMSE": error
    })

forest_regression_table = pd.DataFrame(forest_regression_rows)
forest_regression_index = int(np.argmin(forest_regression_errors))
forest_regression_model = forest_regression_models[forest_regression_index]
forest_regression_prediction = forest_regression_model.predict(Xval)
regression_models["Random forest"] = (forest_regression_model, Xtr.columns.tolist())
regression_results.append({
    "Model": "Random forest",
    "Setting": forest_candidate_counts[forest_regression_index],
    "Training RMSE": np.sqrt(mean_squared_error(yregtr, forest_regression_model.predict(Xtr))),
    **regression_metrics(yregval, forest_regression_prediction)
})
print("\nRANDOM FOREST REGRESSION SETTINGS")
print(forest_regression_table.round(2).to_string(index=False))

# Boosting is tuned using learning rate, number of trees, and tree depth.
boosting_regression_models = []
boosting_regression_errors = []
boosting_regression_rows = []
for learning_rate in [0.03, 0.10]:
    for number_of_trees in [100, 200]:
        for depth in [1, 2, 3]:
            model = GradientBoostingRegressor(
                learning_rate=learning_rate,
                n_estimators=number_of_trees,
                max_depth=depth,
                random_state=1
            )
            model.fit(Xtr, yregtr)
            prediction = model.predict(Xval)
            error = np.sqrt(mean_squared_error(yregval, prediction))
            boosting_regression_models.append(model)
            boosting_regression_errors.append(error)
            boosting_regression_rows.append({
                "Learning rate": learning_rate,
                "Number of trees": number_of_trees,
                "Tree depth": depth,
                "Validation RMSE": error
            })

boosting_regression_table = pd.DataFrame(boosting_regression_rows)
boosting_regression_index = int(np.argmin(boosting_regression_errors))
boosting_regression_model = boosting_regression_models[boosting_regression_index]
boosting_regression_prediction = boosting_regression_model.predict(Xval)
regression_models["Gradient boosting"] = (
    boosting_regression_model, Xtr.columns.tolist()
)
regression_results.append({
    "Model": "Gradient boosting",
    "Setting": str(boosting_regression_table.iloc[boosting_regression_index][
        ["Learning rate", "Number of trees", "Tree depth"]
    ].to_dict()),
    "Training RMSE": np.sqrt(mean_squared_error(yregtr, boosting_regression_model.predict(Xtr))),
    **regression_metrics(yregval, boosting_regression_prediction)
})
print("\nBOOSTING REGRESSION SETTINGS")
print(boosting_regression_table.round(3).to_string(index=False))

regression_table = pd.DataFrame(regression_results).sort_values("RMSE")
print("\nREGRESSION VALIDATION COMPARISON")
print(regression_table.round(3).to_string(index=False))
regression_table.to_csv("Part3_Regression_Validation_Results.csv", index=False)

plt.bar(regression_table["Model"], regression_table["RMSE"])
plt.xticks(rotation=70, ha="right")
plt.ylabel("Validation RMSE ($)")
plt.title("Figure 13: Regression Model Comparison")
plt.tight_layout()
plt.show()

# Display the feature importance from the selected random forest.
importance = pd.Series(
    forest_regression_model.feature_importances_,
    index=Xtr.columns
).sort_values(ascending=False)
print("\nRANDOM FOREST REGRESSION FEATURE IMPORTANCE")
print(importance.head(15).round(4))
importance.head(15).sort_values().plot(kind="barh")
plt.xlabel("Feature Importance")
plt.title("Figure 14: Random Forest Feature Importance")
plt.tight_layout()
plt.show()


# Part 3: compare classification models using the same rows.

print("\nPART 3: CLASSIFICATION MODEL COMPARISON")
print("The positive class is No: listings that did not go under contract within 30 days.")


def classification_metrics(actual, probabilities, threshold=0.50):
    probabilities = np.asarray(probabilities).ravel()
    predicted = np.where(probabilities >= threshold, "No", "Yes")
    matrix = confusion_matrix(actual, predicted, labels=["Yes", "No"])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "Threshold": threshold,
        "Accuracy": accuracy_score(actual, predicted),
        "Sensitivity for No": tp / (tp + fn) if (tp + fn) > 0 else np.nan,
        "Specificity for Yes": tn / (tn + fp) if (tn + fp) > 0 else np.nan,
        "Precision for No": tp / (tp + fp) if (tp + fp) > 0 else np.nan,
        "AUC for No": roc_auc_score((actual == "No").astype(int), probabilities),
        "Log Loss": np.nan,
        "Confusion Matrix": matrix
    }


def get_no_probability(model, predictors):
    return probability_for_class(model, predictors, "No")


classification_models = {}
classification_results = []

# Majority-class benchmark.
majority_class = yclasstr.mode().iloc[0]
majority_prediction = np.repeat(majority_class, len(yclassval))
majority_no_probability = np.repeat((yclasstr == "No").mean(), len(yclassval))
majority_metrics = classification_metrics(yclassval, majority_no_probability)
majority_matrix = confusion_matrix(
    yclassval, majority_prediction, labels=["Yes", "No"]
)
print("Majority-class benchmark predicts:", majority_class)
print("Majority-class validation accuracy:", accuracy_score(yclassval, majority_prediction))
classification_results.append({
    "Model": "Majority-class benchmark",
    "Training accuracy": (yclasstr == majority_class).mean(),
    **{key: value for key, value in majority_metrics.items()
       if key not in ["Confusion Matrix", "Threshold", "Log Loss"]},
    "Validation Log Loss": log_loss(
        yclassval,
        np.column_stack((1 - majority_no_probability, majority_no_probability)),
        labels=["Yes", "No"]
    )
})

# Logistic regression with all available predictors.
logistic_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=10000)
)
logistic_model.fit(Xtr, yclasstr)
logistic_probability = get_no_probability(logistic_model, Xval)
logistic_metrics = classification_metrics(yclassval, logistic_probability)
classification_models["Logistic regression"] = (logistic_model, Xtr.columns.tolist())
classification_results.append({
    "Model": "Logistic regression",
    "Training accuracy": accuracy_score(yclasstr, logistic_model.predict(Xtr)),
    **{key: value for key, value in logistic_metrics.items()
       if key not in ["Confusion Matrix", "Threshold", "Log Loss"]},
    "Validation Log Loss": log_loss(
        yclassval,
        logistic_model.predict_proba(Xval),
        labels=logistic_model.classes_
    )
})

# Backward-selected logistic regression from Part 2.
backward_class_probability = get_no_probability(
    backward_classification_model,
    Xval[backward_classification_predictors]
)
backward_class_metrics = classification_metrics(yclassval, backward_class_probability)
classification_models["Backward-selected logistic regression"] = (
    backward_classification_model, backward_classification_predictors
)
classification_results.append({
    "Model": "Backward-selected logistic regression",
    "Training accuracy": accuracy_score(
        yclasstr,
        backward_classification_model.predict(Xtr[backward_classification_predictors])
    ),
    **{key: value for key, value in backward_class_metrics.items()
       if key not in ["Confusion Matrix", "Threshold", "Log Loss"]},
    "Validation Log Loss": log_loss(
        yclassval,
        backward_classification_model.predict_proba(Xval[backward_classification_predictors]),
        labels=backward_classification_model.classes_
    )
})

# Linear discriminant analysis.
lda_model = LinearDiscriminantAnalysis()
lda_model.fit(Xtr, yclasstr)
lda_probability = get_no_probability(lda_model, Xval)
lda_metrics = classification_metrics(yclassval, lda_probability)
classification_models["LDA"] = (lda_model, Xtr.columns.tolist())
classification_results.append({
    "Model": "LDA",
    "Training accuracy": accuracy_score(yclasstr, lda_model.predict(Xtr)),
    **{key: value for key, value in lda_metrics.items()
       if key not in ["Confusion Matrix", "Threshold", "Log Loss"]},
    "Validation Log Loss": log_loss(
        yclassval, lda_model.predict_proba(Xval), labels=lda_model.classes_
    )
})

# Quadratic discriminant analysis.
qda_model = QuadraticDiscriminantAnalysis()
qda_model.fit(Xtr, yclasstr)
qda_probability = get_no_probability(qda_model, Xval)
qda_metrics = classification_metrics(yclassval, qda_probability)
classification_models["QDA"] = (qda_model, Xtr.columns.tolist())
classification_results.append({
    "Model": "QDA",
    "Training accuracy": accuracy_score(yclasstr, qda_model.predict(Xtr)),
    **{key: value for key, value in qda_metrics.items()
       if key not in ["Confusion Matrix", "Threshold", "Log Loss"]},
    "Validation Log Loss": log_loss(
        yclassval, qda_model.predict_proba(Xval), labels=qda_model.classes_
    )
})

# Gaussian naive Bayes.
naive_bayes_model = GaussianNB()
naive_bayes_model.fit(Xtr, yclasstr)
naive_bayes_probability = get_no_probability(naive_bayes_model, Xval)
naive_bayes_metrics = classification_metrics(yclassval, naive_bayes_probability)
classification_models["Gaussian naive Bayes"] = (
    naive_bayes_model, Xtr.columns.tolist()
)
classification_results.append({
    "Model": "Gaussian naive Bayes",
    "Training accuracy": accuracy_score(yclasstr, naive_bayes_model.predict(Xtr)),
    **{key: value for key, value in naive_bayes_metrics.items()
       if key not in ["Confusion Matrix", "Threshold", "Log Loss"]},
    "Validation Log Loss": log_loss(
        yclassval,
        naive_bayes_model.predict_proba(Xval),
        labels=naive_bayes_model.classes_
    )
})

# KNN is standardized and compared across different values of k.
k_values = [5, 10, 15, 25, 35, 45]
knn_models = []
knn_losses = []
knn_rows = []
for k in k_values:
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k)
    )
    model.fit(Xtr, yclasstr)
    probabilities = get_no_probability(model, Xval)
    loss = log_loss(
        yclassval,
        model.predict_proba(Xval),
        labels=model.classes_
    )
    knn_models.append(model)
    knn_losses.append(loss)
    knn_rows.append({"k": k, "Validation Log Loss": loss})
knn_index = int(np.argmin(knn_losses))
knn_k = k_values[knn_index]
knn_model = knn_models[knn_index]
knn_probability = get_no_probability(knn_model, Xval)
knn_metrics = classification_metrics(yclassval, knn_probability)
classification_models["KNN"] = (knn_model, Xtr.columns.tolist())
classification_results.append({
    "Model": "KNN (k=" + str(knn_k) + ")",
    "Training accuracy": accuracy_score(yclasstr, knn_model.predict(Xtr)),
    **{key: value for key, value in knn_metrics.items()
       if key not in ["Confusion Matrix", "Threshold", "Log Loss"]},
    "Validation Log Loss": log_loss(
        yclassval, knn_model.predict_proba(Xval), labels=knn_model.classes_
    )
})
print("\nKNN TUNING")
print(pd.DataFrame(knn_rows).round(4).to_string(index=False))
print("Selected k:", knn_k)

plt.plot(k_values, knn_losses, marker="o")
plt.xlabel("Number of Neighbors (k)")
plt.ylabel("Validation Log Loss")
plt.title("Figure 15: KNN Tuning")
plt.tight_layout()
plt.show()

# Prune a classification tree using candidate alpha values from the training data.
large_classification_tree = DecisionTreeClassifier(random_state=1)
large_classification_tree.fit(Xtr, yclasstr)
classification_pruning_path = large_classification_tree.cost_complexity_pruning_path(
    Xtr, yclasstr
)
classification_alphas = classification_pruning_path.ccp_alphas
if len(classification_alphas) > 30:
    alpha_positions = np.linspace(0, len(classification_alphas) - 1, 30, dtype=int)
    classification_alphas = classification_alphas[np.unique(alpha_positions)]

classification_tree_models = []
classification_tree_losses = []
classification_tree_rows = []
for alpha in classification_alphas:
    model = DecisionTreeClassifier(ccp_alpha=float(alpha), random_state=1)
    model.fit(Xtr, yclasstr)
    probabilities = model.predict_proba(Xval)
    loss = log_loss(yclassval, probabilities, labels=model.classes_)
    classification_tree_models.append(model)
    classification_tree_losses.append(loss)
    classification_tree_rows.append({
        "ccp_alpha": alpha,
        "Leaves": model.get_n_leaves(),
        "Validation Log Loss": loss,
        "Training Accuracy": accuracy_score(yclasstr, model.predict(Xtr))
    })

classification_tree_table = pd.DataFrame(classification_tree_rows)
classification_tree_index = int(np.argmin(classification_tree_losses))
classification_tree_alpha = classification_alphas[classification_tree_index]
classification_tree_model = classification_tree_models[classification_tree_index]
classification_tree_probability = get_no_probability(classification_tree_model, Xval)
classification_tree_metrics = classification_metrics(
    yclassval, classification_tree_probability
)
classification_models["Pruned classification tree"] = (
    classification_tree_model, Xtr.columns.tolist()
)
classification_results.append({
    "Model": "Pruned classification tree",
    "Setting": classification_tree_alpha,
    "Training accuracy": accuracy_score(yclasstr, classification_tree_model.predict(Xtr)),
    **{key: value for key, value in classification_tree_metrics.items()
       if key not in ["Confusion Matrix", "Threshold", "Log Loss"]},
    "Validation Log Loss": log_loss(
        yclassval,
        classification_tree_model.predict_proba(Xval),
        labels=classification_tree_model.classes_
    )
})
print("Classification tree selected ccp_alpha:", classification_tree_alpha)
print("Classification tree leaves:", classification_tree_model.get_n_leaves())

plt.plot(
    classification_tree_table["Leaves"],
    classification_tree_table["Validation Log Loss"],
    marker="o"
)
plt.xlabel("Number of Leaves")
plt.ylabel("Validation Log Loss")
plt.title("Figure 16: Classification Tree Pruning")
plt.tight_layout()
plt.show()

# Bagging uses all predictors as candidates at each split.
bagging_classification_model = RandomForestClassifier(
    n_estimators=200,
    max_features=1.0,
    bootstrap=True,
    oob_score=True,
    random_state=1,
    n_jobs=-1
)
bagging_classification_model.fit(Xtr, yclasstr)
bagging_classification_probability = get_no_probability(
    bagging_classification_model, Xval
)
bagging_classification_metrics = classification_metrics(
    yclassval, bagging_classification_probability
)
classification_models["Bagging"] = (
    bagging_classification_model, Xtr.columns.tolist()
)
classification_results.append({
    "Model": "Bagging",
    "Training accuracy": accuracy_score(
        yclasstr, bagging_classification_model.predict(Xtr)
    ),
    **{key: value for key, value in bagging_classification_metrics.items()
       if key not in ["Confusion Matrix", "Threshold", "Log Loss"]},
    "Validation Log Loss": log_loss(
        yclassval,
        bagging_classification_model.predict_proba(Xval),
        labels=bagging_classification_model.classes_
    )
})
print("Bagging OOB accuracy:", bagging_classification_model.oob_score_)

# Random forest uses a random subset of predictors at each split.
random_forest_classification_model = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    bootstrap=True,
    oob_score=True,
    random_state=1,
    n_jobs=-1
)
random_forest_classification_model.fit(Xtr, yclasstr)
random_forest_classification_probability = get_no_probability(
    random_forest_classification_model, Xval
)
random_forest_classification_metrics = classification_metrics(
    yclassval, random_forest_classification_probability
)
classification_models["Random forest"] = (
    random_forest_classification_model, Xtr.columns.tolist()
)
classification_results.append({
    "Model": "Random forest",
    "Training accuracy": accuracy_score(
        yclasstr, random_forest_classification_model.predict(Xtr)
    ),
    **{key: value for key, value in random_forest_classification_metrics.items()
       if key not in ["Confusion Matrix", "Threshold", "Log Loss"]},
    "Validation Log Loss": log_loss(
        yclassval,
        random_forest_classification_model.predict_proba(Xval),
        labels=random_forest_classification_model.classes_
    )
})
print("Random forest OOB accuracy:", random_forest_classification_model.oob_score_)

# Boosting is tuned using learning rate, number of trees, and tree depth.
boosting_classification_models = []
boosting_classification_rows = []
for learning_rate in [0.03, 0.10]:
    for number_of_trees in [100, 200]:
        for depth in [1, 2, 3]:
            model = GradientBoostingClassifier(
                learning_rate=learning_rate,
                n_estimators=number_of_trees,
                max_depth=depth,
                random_state=1
            )
            model.fit(Xtr, yclasstr)
            probabilities = model.predict_proba(Xval)
            loss = log_loss(yclassval, probabilities, labels=model.classes_)
            no_probability = get_no_probability(model, Xval)
            auc = roc_auc_score((yclassval == "No").astype(int), no_probability)
            boosting_classification_models.append(model)
            boosting_classification_rows.append({
                "Learning rate": learning_rate,
                "Number of trees": number_of_trees,
                "Tree depth": depth,
                "Validation Log Loss": loss,
                "AUC for No": auc
            })

boosting_classification_table = pd.DataFrame(boosting_classification_rows)
boosting_classification_index = int(
    boosting_classification_table["Validation Log Loss"].idxmin()
)
boosting_classification_model = boosting_classification_models[
    boosting_classification_index
]
boosting_classification_probability = get_no_probability(
    boosting_classification_model, Xval
)
boosting_classification_metrics = classification_metrics(
    yclassval, boosting_classification_probability
)
classification_models["Gradient boosting"] = (
    boosting_classification_model, Xtr.columns.tolist()
)
classification_results.append({
    "Model": "Gradient boosting",
    "Training accuracy": accuracy_score(
        yclasstr, boosting_classification_model.predict(Xtr)
    ),
    **{key: value for key, value in boosting_classification_metrics.items()
       if key not in ["Confusion Matrix", "Threshold", "Log Loss"]},
    "Validation Log Loss": log_loss(
        yclassval,
        boosting_classification_model.predict_proba(Xval),
        labels=boosting_classification_model.classes_
    )
})
print("\nBOOSTING CLASSIFICATION SETTINGS")
print(boosting_classification_table.round(4).to_string(index=False))

classification_table = pd.DataFrame(classification_results).sort_values(
    "AUC for No", ascending=False
)
print("\nCLASSIFICATION VALIDATION COMPARISON AT 0.50")
print(classification_table.round(4).to_string(index=False))
classification_table.to_csv("Part3_Classification_Validation_Results.csv", index=False)

# Compare ROC curves on the validation data.
plt.figure(figsize=(8, 6))
roc_models = {
    "Logistic regression": logistic_model,
    "Backward-selected logistic": backward_classification_model,
    "LDA": lda_model,
    "QDA": qda_model,
    "Gaussian naive Bayes": naive_bayes_model,
    "KNN": knn_model,
    "Pruned tree": classification_tree_model,
    "Bagging": bagging_classification_model,
    "Random forest": random_forest_classification_model,
    "Gradient boosting": boosting_classification_model
}
for name, model in roc_models.items():
    if name == "Backward-selected logistic":
        probabilities = get_no_probability(
            model, Xval[backward_classification_predictors]
        )
    else:
        probabilities = get_no_probability(model, Xval)
    false_positive_rate, true_positive_rate, _ = roc_curve(
        (yclassval == "No").astype(int), probabilities
    )
    area = roc_auc_score((yclassval == "No").astype(int), probabilities)
    plt.plot(false_positive_rate, true_positive_rate, label=f"{name} (AUC={area:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("Sensitivity for No")
plt.title("Figure 17: Validation ROC Curves")
plt.legend(fontsize=7)
plt.tight_layout()
plt.show()


# Part 4: choose models using validation results, then evaluate the test set once.

print("\nPART 4: FINAL MODEL SELECTION")

# Choose the regression model with the lowest validation RMSE, excluding the mean benchmark.
regression_candidates = regression_table[
    regression_table["Model"] != "Mean-only benchmark"
]
chosen_regression_name = regression_candidates.iloc[0]["Model"]
chosen_regression_model, chosen_regression_columns = regression_models[chosen_regression_name]
print("Selected regression model:", chosen_regression_name)
print("Validation RMSE:", round(regression_candidates.iloc[0]["RMSE"], 2))

if chosen_regression_columns:
    test_regression_prediction = chosen_regression_model.predict(
        Xtest[chosen_regression_columns]
    )
else:
    test_regression_prediction = np.repeat(yregtr.mean(), len(yregtest))

regression_test_metrics = regression_metrics(yregtest, test_regression_prediction)
print("Test RMSE:", round(regression_test_metrics["RMSE"], 2))
print("Test MAE:", round(regression_test_metrics["MAE"], 2))
print("Test R-squared:", round(regression_test_metrics["R-squared"], 4))

# Select the classifier with the highest validation AUC for the No class.
classification_candidates = classification_table[
    classification_table["Model"] != "Majority-class benchmark"
]
chosen_classification_name = classification_candidates.iloc[0]["Model"]
chosen_classification_model, chosen_classification_columns = classification_models[
    chosen_classification_name
]
print("Selected classification model:", chosen_classification_name)

if chosen_classification_name == "Backward-selected logistic regression":
    selected_validation_probability = get_no_probability(
        chosen_classification_model,
        Xval[chosen_classification_columns]
    )
else:
    selected_validation_probability = get_no_probability(
        chosen_classification_model, Xval
    )

# Compare the class thresholds using validation data only.
threshold_rows = []
for threshold in [0.30, 0.50, 0.70]:
    metrics = classification_metrics(
        yclassval, selected_validation_probability, threshold
    )
    threshold_rows.append({
        "Threshold": threshold,
        "Accuracy": metrics["Accuracy"],
        "Sensitivity for No": metrics["Sensitivity for No"],
        "Specificity for Yes": metrics["Specificity for Yes"],
        "Precision for No": metrics["Precision for No"]
    })
threshold_table = pd.DataFrame(threshold_rows)
print("\nVALIDATION THRESHOLD COMPARISON")
print(threshold_table.round(4).to_string(index=False))
threshold_table.to_csv("Part4_Validation_Threshold_Results.csv", index=False)

# Choose the highest threshold that identifies at least 70% of slow listings.
# This prioritizes finding listings that need follow-up over maximizing accuracy.
minimum_no_sensitivity = 0.70
eligible_thresholds = threshold_table[
    threshold_table["Sensitivity for No"] >= minimum_no_sensitivity
]

if len(eligible_thresholds) > 0:
    best_threshold_row = eligible_thresholds.sort_values(
        "Threshold", ascending=False
    ).iloc[0]
else:
    # If no threshold reaches the target, choose the one with the highest sensitivity.
    best_threshold_row = threshold_table.sort_values(
        ["Sensitivity for No", "Threshold"], ascending=[False, False]
    ).iloc[0]

chosen_threshold = float(best_threshold_row["Threshold"])
print("Minimum target sensitivity for No:", minimum_no_sensitivity)
print("Selected probability threshold for No:", chosen_threshold)
print("Validation sensitivity for No at selected threshold:",
      round(best_threshold_row["Sensitivity for No"], 4))

if chosen_classification_name == "Backward-selected logistic regression":
    test_classification_probability = get_no_probability(
        chosen_classification_model,
        Xtest[chosen_classification_columns]
    )
else:
    test_classification_probability = get_no_probability(
        chosen_classification_model, Xtest
    )

test_classification_metrics = classification_metrics(
    yclasstest,
    test_classification_probability,
    chosen_threshold
)
print("\nFINAL TEST CONFUSION MATRIX")
print("Actual rows and predicted columns; order is Yes, No")
print(test_classification_metrics["Confusion Matrix"])
print("Accuracy:", round(test_classification_metrics["Accuracy"], 4))
print("Sensitivity for No:", round(test_classification_metrics["Sensitivity for No"], 4))
print("Specificity for Yes:", round(test_classification_metrics["Specificity for Yes"], 4))
print("Precision for No:", round(test_classification_metrics["Precision for No"], 4))
print("Test AUC for No:", round(test_classification_metrics["AUC for No"], 4))
print("Test Log Loss:", round(log_loss(
    yclasstest,
    chosen_classification_model.predict_proba(
        Xtest[chosen_classification_columns]
        if chosen_classification_name == "Backward-selected logistic regression"
        else Xtest
    ),
    labels=chosen_classification_model.classes_
), 4))


# Part 5: create the final visuals and print the results for the report.

plt.scatter(yregtest, test_regression_prediction, alpha=0.65)
minimum_value = min(yregtest.min(), np.min(test_regression_prediction))
maximum_value = max(yregtest.max(), np.max(test_regression_prediction))
plt.plot([minimum_value, maximum_value], [minimum_value, maximum_value], linestyle="--")
plt.xlabel("Actual Sale Price ($)")
plt.ylabel("Predicted Sale Price ($)")
plt.title("Figure 18: Final Test Observed vs Predicted Sale Price")
plt.tight_layout()
plt.show()

false_positive_rate, true_positive_rate, thresholds = roc_curve(
    (yclasstest == "No").astype(int),
    test_classification_probability
)
auc_test = roc_auc_score(
    (yclasstest == "No").astype(int),
    test_classification_probability
)
threshold_index = int(np.argmin(np.abs(thresholds - chosen_threshold)))
plt.plot(false_positive_rate, true_positive_rate, label=f"AUC = {auc_test:.3f}")
plt.scatter(
    false_positive_rate[threshold_index],
    true_positive_rate[threshold_index],
    label=f"Selected threshold = {chosen_threshold:.2f}"
)
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("Sensitivity for No")
plt.title("Figure 19: Final Test ROC Curve")
plt.legend()
plt.tight_layout()
plt.show()

confusion = test_classification_metrics["Confusion Matrix"]
plt.imshow(confusion)
plt.xticks([0, 1], ["Predicted Yes", "Predicted No"])
plt.yticks([0, 1], ["Actual Yes", "Actual No"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(confusion[i, j]), ha="center", va="center")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Figure 20: Final Test Confusion Matrix")
plt.tight_layout()
plt.show()

# Show the selected tree rules when a tree-based method is selected.
if chosen_regression_name == "Pruned regression tree":
    print("\nSELECTED REGRESSION TREE RULES")
    print(export_text(chosen_regression_model, feature_names=list(Xtr.columns)))
    plt.figure(figsize=(16, 8))
    plot_tree(
        chosen_regression_model,
        feature_names=list(Xtr.columns),
        filled=True,
        rounded=True,
        precision=0,
        fontsize=7
    )
    plt.title("Selected Regression Tree")
    plt.tight_layout()
    plt.show()

if chosen_classification_name == "Pruned classification tree":
    print("\nSELECTED CLASSIFICATION TREE RULES")
    print(export_text(chosen_classification_model, feature_names=list(Xtr.columns)))
    plt.figure(figsize=(16, 8))
    plot_tree(
        chosen_classification_model,
        feature_names=list(Xtr.columns),
        class_names=list(chosen_classification_model.classes_),
        filled=True,
        rounded=True,
        fontsize=7
    )
    plt.title("Selected Classification Tree")
    plt.tight_layout()
    plt.show()

print("\nFINAL RESULTS TO USE IN THE REPORT")
print("Regression model:", chosen_regression_name)
print("Regression validation RMSE:", round(regression_candidates.iloc[0]["RMSE"], 2))
print("Regression test RMSE:", round(regression_test_metrics["RMSE"], 2))
print("Regression test MAE:", round(regression_test_metrics["MAE"], 2))
print("Regression test R-squared:", round(regression_test_metrics["R-squared"], 4))
print("Classification model:", chosen_classification_name)
print("Classification threshold:", chosen_threshold)
print("Classification test accuracy:", round(test_classification_metrics["Accuracy"], 4))
print("Classification test sensitivity for No:", round(test_classification_metrics["Sensitivity for No"], 4))
print("Classification test specificity for Yes:", round(test_classification_metrics["Specificity for Yes"], 4))
print("Classification test AUC for No:", round(test_classification_metrics["AUC for No"], 4))
print("The test data were not used to fit models, select features, or tune settings.")
print("Important limitation: the dataset contains homes that eventually sold, so results may not generalize to listings that never sell.")
