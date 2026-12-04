import argparse
import subprocess
import sys
from prefect import flow, task

# Import des fonctions modulaires depuis main.py (Étape 2.1)
from main import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
)

TARGET_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


# --- ÉTAPE 6 : Récupération du dépôt Git ---
@task(name="Git Pull", retries=1)
def git_pull_task():
    subprocess.run(["git", "pull"], check=True)


# --- ÉTAPE 2.1 : Tâches de base ---
@task(name="Installer les dépendances")
def install_dependencies_task():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True,
    )


# --- ÉTAPE 4 : Qualité, sécurité et tests (ciblés sur les 3 fichiers) ---
@task(name="Formatage du code (Black)")
def format_code_task():
    subprocess.run([sys.executable, "-m", "black", *TARGET_FILES], check=True)


@task(name="Qualité du code (Flake8)")
def lint_code_task():
    subprocess.run(
        [sys.executable, "-m", "flake8", "--max-line-length=100", *TARGET_FILES],
        check=True,
    )


@task(name="Sécurité du code (Bandit)")
def security_code_task():
    subprocess.run([sys.executable, "-m", "bandit", "-ll", *TARGET_FILES], check=True)


@task(name="Exécution des tests unitaires (Pytest)")
def unit_tests_task():
    subprocess.run([sys.executable, "-m", "pytest", "tests/"], check=True)


# --- ÉTAPE 2.1 : Tâches ML ---
@task(name="Préparation des données")
def prepare_data_task():
    return prepare_data()


@task(name="Entraînement du modèle")
def train_model_task(data):
    X_train, _, y_train, _ = data
    return train_model(X_train, y_train)


@task(name="Sauvegarder le modèle")
def save_model_task(model):
    save_model(model)


@task(name="Charger le modèle")
def load_model_task():
    return load_model()


@task(name="Évaluer le modèle")
def evaluate_model_task(model, data):
    _, X_test, _, y_test = data
    return evaluate_model(model, X_test, y_test)


# --- ÉTAPE 2.2 & 4 : Définition des Flows ---
@flow(name="code")
def code_flow():
    format_code_task()
    lint_code_task()
    security_code_task()
    unit_tests_task()


@flow(name="train")
def train_flow():
    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model)
    return model, data


@flow(name="evaluate")
def evaluate_flow():
    data = prepare_data_task()
    model = load_model_task()
    return evaluate_model_task(model, data)


@flow(name="all")
def all_flow():
    # Étape 4 : exécuter la vérification du code avant la préparation des données
    code_flow()
    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model)
    return evaluate_model_task(model, data)


# --- ÉTAPE 3 : Lancement via arguments CLI ---

@task(name="Demarrer l'API FastAPI")
def start_api_task():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ],
        check=True,
    )


@flow(name="api")
def api_flow():
    start_api_task()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exécution des flows Prefect MLOps")
    parser.add_argument(
        "--flow",
        type=str,
        required=True,
        choices=["all", "train", "entrainement", "evaluate", "code", "api"],
        help="Nom du flow à exécuter",
    )
    args = parser.parse_args()

    if args.flow == "all":
        all_flow()
    elif args.flow in ("train", "entrainement"):
        train_flow()
    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "code":
        code_flow()
    elif args.flow == "api":
        api_flow()
