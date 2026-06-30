import yaml
from sklearn.model_selection import train_test_split

from data_loader import load_data
from features import prepare_features
from model import get_model
from evaluate import evaluate

with open("../config/config.yaml", "r") as file:
    config = yaml.safe_load(file)

    print(config)
    print(config["data"]["path"])

df = load_data(config["data"]["path"])

X, y = prepare_features(df)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=config["model"]["test_size"],
    random_state=config["model"]["random_state"],
)

model = get_model()
model.fit(X_train, y_train)

accuracy = evaluate(model, X_test, y_test)

print(f"Accuracy: {accuracy}")

with open("../logs/experiment_log.txt", "a") as f:
    f.write(f"Accuracy: {accuracy}\n")