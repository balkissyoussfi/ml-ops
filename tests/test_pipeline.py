import pandas as pd
from main import FEATURES, prepare_data, train_model, load_model, save_model, evaluate_model


def test_prepare_data_shapes():
    X_train, X_test, y_train, y_test = prepare_data("Churn_Modelling.csv")
    assert len(X_train) > 0 and len(X_test) > 0
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert list(X_train.columns) == FEATURES


def test_train_save_load_evaluate(tmp_path):
    X_train, X_test, y_train, y_test = prepare_data("Churn_Modelling.csv")
    model = train_model(X_train, y_train)
    model_path = tmp_path / "test_model.joblib"
    save_model(model, str(model_path))
    loaded = load_model(str(model_path))
    preds = loaded.predict(X_test.head(5))
    assert len(preds) == 5
    evaluate_model(loaded, X_test, y_test)
