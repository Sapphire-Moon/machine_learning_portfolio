"""Stage 3: train models, pick the best one fairly, and save it."""  # Docstring: says what this file does.
import json  # Saves the final scores to a small text file (JSON) for the README.

import joblib  # Saves the trained model to a file, so later stages can load it.
from sklearn.compose import ColumnTransformer  # Applies different preparation steps to different columns.
from sklearn.dummy import DummyClassifier  # A "fake" model that always guesses the most common answer. Our baseline.
from sklearn.ensemble import RandomForestClassifier  # Many decision trees voting together.
from sklearn.linear_model import LogisticRegression  # A simple, classic model that draws a line between leavers and stayers.
from sklearn.metrics import (  # Scores that measure how good a model is.
    confusion_matrix,  # A 2x2 table: correct and wrong guesses for each group.
    f1_score,  # A balance of precision and recall in one number.
    precision_score,  # Of the customers we flag as leaving, how many really left?
    recall_score,  # Of the customers who really left, how many did we catch?
    roc_auc_score,  # How well the model ranks leavers above stayers. 0.5 = guessing, 1.0 = perfect.
)  # Closes the import list.
from sklearn.model_selection import cross_val_score, train_test_split  # Tools to split data and test fairly.
from sklearn.pipeline import Pipeline  # Joins preparation + model into one object, so they always run together.
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # Turn text into numbers; put numbers on the same scale.

from src.config import (  # Reuse settings from config.py.
    CATEGORICAL_FEATURES, MODEL_DIR, MODEL_PATH, NUMERIC_FEATURES,  # Column lists and model paths.
    RANDOM_STATE, ROOT, TARGET, TEST_SIZE,  # Seed, project folder, target column, test share.
)  # Closes the import list.
from src.data import load_clean  # The helper from Stage 2 that loads the clean data.


def make_preprocessor() -> ColumnTransformer:  # Builds the "preparation" step that runs before any model.
    return ColumnTransformer([  # A list of (name, step, columns) rules.
        ("num", StandardScaler(), NUMERIC_FEATURES),  # Rescale number columns so big numbers (TotalCharges) do not drown small ones (tenure).
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),  # Turn each text choice into its own 0/1 column. "ignore" stops crashes on a new, unseen choice.
    ])  # Closes the list and the ColumnTransformer.


def main() -> None:  # Runs when you start this file directly.
    df = load_clean()  # Load the clean data from Stage 2.
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]  # X = the inputs (everything we know about a customer).
    y = df[TARGET]  # y = the answer we want to predict (1 = left, 0 = stayed).

    X_train, X_test, y_train, y_test = train_test_split(  # Split customers into a training set and a hidden test set.
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE  # 20% hidden; stratify keeps the 26.5% leave rate the same in both parts.
    )  # Closes the call.

    models = {  # The candidates we will compare. Name -> model.
        "Baseline (always 'stays')": DummyClassifier(strategy="most_frequent"),  # Always predicts "stays". Any real model must beat this.
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),  # class_weight="balanced" makes the smaller "left" group count more, so it is not ignored.
        "Random Forest": RandomForestClassifier(  # 300 trees; each needs at least 5 customers per leaf, which stops it memorising noise.
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=RANDOM_STATE  # Same balancing idea; fixed seed for repeatable results.
        ),  # Closes the Random Forest.
    }  # Closes the dictionary.

    print("Step 1: choose a model with 5-fold cross-validation on the training set only")  # Heading.
    cv_scores = {}  # Will hold each model's average cross-validation score.
    for name, model in models.items():  # Try each model in turn.
        pipe = Pipeline([("prep", make_preprocessor()), ("model", model)])  # Preparation + model, glued together.
        scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc")  # Train on 4/5 of the training set, test on the other 1/5, five times over.
        cv_scores[name] = scores.mean()  # Keep the average of the five scores.
        print(f"  {name:<28} ROC-AUC {scores.mean():.3f} (+/- {scores.std():.3f})")  # Show the average and how much it varied.

    best_name = max((n for n in models if not n.startswith("Baseline")), key=cv_scores.get)  # Pick the real model with the highest average. The baseline is never chosen.
    print(f"\nChosen model: {best_name}")  # Announce the winner.

    print("\nStep 2: final exam on the hidden test set (used only once)")  # Heading.
    results = {}  # Will hold the final scores for every model.
    for name, model in models.items():  # Score every model, so the README can compare them.
        pipe = Pipeline([("prep", make_preprocessor()), ("model", model)])  # Rebuild a fresh pipeline.
        pipe.fit(X_train, y_train)  # Train on the full training set.
        proba = pipe.predict_proba(X_test)[:, 1]  # Each test customer's chance of leaving (0 to 1).
        pred = pipe.predict(X_test)  # A yes/no decision for each test customer (yes if chance is 0.5 or more).
        results[name] = {  # Save the scores, rounded to 3 decimals.
            "roc_auc": round(roc_auc_score(y_test, proba), 3),  # Ranking quality.
            "precision": round(precision_score(y_test, pred, zero_division=0), 3),  # zero_division=0 avoids a warning for the baseline, which never says "leaves".
            "recall": round(recall_score(y_test, pred), 3),  # Share of real leavers we caught.
            "f1": round(f1_score(y_test, pred, zero_division=0), 3),  # Balance of the two above.
        }  # Closes the dictionary.
        if name == best_name:  # Only for the chosen model:
            best_pipe = pipe  # keep it, so we can save it below,
            tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()  # and count its four kinds of right and wrong answers.

    print(f"  {'Model':<28}{'ROC-AUC':>9}{'Precision':>11}{'Recall':>8}{'F1':>7}")  # Table header.
    for name, r in results.items():  # One row per model.
        print(f"  {name:<28}{r['roc_auc']:>9.3f}{r['precision']:>11.3f}{r['recall']:>8.3f}{r['f1']:>7.3f}")  # Print its scores in neat columns.

    print(f"\n{best_name} on {len(y_test)} test customers:")  # Heading for the plain-words summary.
    print(f"  Caught {tp} of {tp + fn} customers who really left")  # True positives out of all real leavers.
    print(f"  Missed {fn} who left")  # False negatives: leavers we said would stay.
    print(f"  Wrongly flagged {fp} of {tn + fp} customers who stayed")  # False positives: stayers we said would leave.

    MODEL_DIR.mkdir(parents=True, exist_ok=True)  # Create the models folder if needed.
    joblib.dump(best_pipe, MODEL_PATH)  # Save the chosen pipeline (preparation + model) as one file.
    metrics_path = ROOT / "reports" / "metrics.json"  # Where the scores will be saved.
    metrics_path.write_text(json.dumps({"chosen_model": best_name, "cv_roc_auc": {k: round(v, 3) for k, v in cv_scores.items()}, "test": results}, indent=2))  # Write all scores as readable JSON.
    print(f"\nModel saved to {MODEL_PATH}")  # Tell the user where the model went.
    print(f"Scores saved to {metrics_path}")  # And where the scores went.


if __name__ == "__main__":  # Only run main() when this file is started directly.
    main()  # Run it.
