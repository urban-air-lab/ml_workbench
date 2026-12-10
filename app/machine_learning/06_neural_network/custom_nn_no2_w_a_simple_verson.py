import os
import copy
import torch
import mlflow
import numpy as np
import pandas as pd

from pathlib import Path
from tempfile import TemporaryDirectory
from dotenv import load_dotenv
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from ual.get_config import get_config
from ual.influx.influx_db_connector import InfluxDBConnector
from ual.influx.influx_query_builder import InfluxQueryBuilder
from ual.influx.sensors import SensorSource
from app.helper import *
from custom_ploters.data_plotter import plot


load_dotenv()


####################### Hyperparameters #######################

EPOCHS = 3000
LEARNING_RATE = 0.001
PATIENCE = 150

HIDDEN_LAYERS = [64, 32]


####################### MLflow Configuration #######################

run_config: dict = get_config("custom_config/custom_nn_run_config.yaml")

if run_config["mlflow_use_custom_config"]:

    config_path = Path("custom_config/custom_mlflow_config.yaml")

    if config_path.is_file():

        mlflow_config = get_config(config_path)

        for key in ["MLFLOW_USERNAME", "MLFLOW_PASSWORD", "MLFLOW_URL"]:
            os.environ[key] = str(mlflow_config[key])

setup_mlflow(run_config)


####################### Load Data from InfluxDB #######################

ual_source = SensorSource.from_strings(
    bucket=run_config["ual_bucket"],
    sensor=run_config["ual_sensor"],
)

lubw_source = SensorSource.from_strings(
    bucket=run_config["lubw_bucket"],
    sensor=run_config["lubw_sensor"],
)

connection = InfluxDBConnector(
    os.getenv("INFLUX_URL"),
    os.getenv("INFLUX_TOKEN"),
    os.getenv("INFLUX_ORG"),
)

inputs_query = (
    InfluxQueryBuilder()
    .set_bucket(ual_source.get_bucket())
    .set_range(run_config["start_time"], run_config["stop_time"])
    .set_topic(ual_source.get_sensor())
    .set_fields(run_config["inputs"])
    .build()
)

target_query = (
    InfluxQueryBuilder()
    .set_bucket(lubw_source.get_bucket())
    .set_range(run_config["start_time"], run_config["stop_time"])
    .set_topic(lubw_source.get_sensor())
    .set_fields(run_config["targets"])
    .build()
)

input_data_ual = connection.query_dataframe(inputs_query)
target_data_lubw = connection.query_dataframe(target_query)


####################### Data Preprocessing #######################

data_processor = (
    DataProcessor(input_data_ual, target_data_lubw)
    .to_hourly()
    .calculate_w_a_difference(["NO2"])
    .remove_nan()
    .align_dataframes_by_time()
)

inputs = data_processor.get_inputs()[["NO2_W_A"]].copy()
targets = data_processor.get_targets()[["NO2"]].copy()

data_processor = (
    DataProcessor(inputs, targets)
    .remove_nan()
    .align_dataframes_by_time()
)

inputs = data_processor.get_inputs()
targets = data_processor.get_targets()


####################### Neural Network #######################

model = nn.Sequential(
    nn.Linear(1, HIDDEN_LAYERS[0]),
    nn.LeakyReLU(0.01),

    nn.Linear(HIDDEN_LAYERS[0], HIDDEN_LAYERS[1]),
    nn.LeakyReLU(0.01),

    nn.Linear(HIDDEN_LAYERS[1], 1),
)


####################### Helper Functions #######################

def to_tensor(data):
    return torch.tensor(data, dtype=torch.float32)


def predict(model, inputs, scaler, target_scaler):

    X = to_tensor(scaler.transform(inputs))

    model.eval()

    with torch.no_grad():
        predictions = model(X).numpy()

    return target_scaler.inverse_transform(predictions).flatten()


def log_prediction_plot(predictions, targets, artifact_file):

    predictions_df = pd.DataFrame(
        predictions,
        index=targets.index,
        columns=targets.columns,
    )

    processor = (
        DataProcessor(predictions_df, targets)
        .remove_nan()
        .align_dataframes_by_time()
    )

    figure = plot(processor, threshold=-100)

    mlflow.log_figure(
        figure,
        artifact_file=artifact_file,
    )


####################### MLflow Run #######################

with mlflow.start_run(
    run_name=f"{run_config['run_name']}_RAW_ADC_NO2_W_A"
) as run:

    print("Run ID:", run.info.run_id)


    ####################### Dataset Splitting #######################

    inputs_train, inputs_temp, targets_train, targets_temp = (
        train_test_split(
            inputs,
            targets,
            test_size=0.3,
            shuffle=False,
        )
    )

    inputs_val, inputs_test, targets_val, targets_test = (
        train_test_split(
            inputs_temp,
            targets_temp,
            test_size=0.5,
            shuffle=False,
        )
    )


    ####################### Standardization #######################

    scaler = StandardScaler()
    target_scaler = StandardScaler()

    X_train = to_tensor(scaler.fit_transform(inputs_train))
    X_val = to_tensor(scaler.transform(inputs_val))

    y_train = to_tensor(target_scaler.fit_transform(targets_train))
    y_val = to_tensor(target_scaler.transform(targets_val))


    ####################### Loss and Optimizer #######################

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )


    ####################### MLflow Parameters #######################

    mlflow.log_params({
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "patience": PATIENCE,
        "optimizer": "Adam",
        "loss_function": "MSE",
        "activation_function": "LeakyReLU",
        "negative_slope": 0.01,
        "hidden_layers": len(HIDDEN_LAYERS),
        "hidden_layers_neurons": HIDDEN_LAYERS,
        "input_features": "NO2_W_A",
        "target_features": "NO2",
        "input_scaler": "StandardScaler",
        "target_scaler": "StandardScaler",
        "train_samples": len(inputs_train),
        "val_samples": len(inputs_val),
        "test_samples": len(inputs_test),
        "batch_size": len(inputs_train),
        "shuffle": False,
    })


    ####################### Training #######################

    best_val_loss = float("inf")
    best_weights = None
    best_epoch = 0
    counter = 0

    for epoch in range(1, EPOCHS + 1):

        # Training
        model.train()

        optimizer.zero_grad()

        loss = criterion(model(X_train), y_train)

        loss.backward()
        optimizer.step()

        # Validation
        model.eval()

        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()

        train_loss = loss.item()

        mlflow.log_metrics({
            "train_loss": train_loss,
            "val_loss": val_loss,
        }, step=epoch)

        # Early stopping
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            counter = 0

        else:
            counter += 1

        if epoch % 10 == 0:

            print(
                f"Epoch {epoch} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f}"
            )

        if counter >= PATIENCE:

            print(f"Early stopping at epoch {epoch}")
            break


    ####################### Restore Best Model #######################

    if best_weights is None:
        raise RuntimeError("No valid model weights found.")

    model.load_state_dict(best_weights)
    model.eval()

    mlflow.log_metrics({
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "trained_epochs": epoch,
    })


    ####################### Test Predictions #######################

    predictions_test = predict(
        model,
        inputs_test,
        scaler,
        target_scaler,
    )

    actual = targets_test.to_numpy().flatten()


    ####################### Evaluation #######################

    metrics = {
        "test_mae": mean_absolute_error(actual, predictions_test),
        "test_rmse": np.sqrt(
            mean_squared_error(actual, predictions_test)
        ),
        "test_r2": r2_score(actual, predictions_test),
    }

    mlflow.log_metrics(metrics)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


    ####################### Save Model to MLflow #######################

    with TemporaryDirectory() as temp_dir:

        model_path = Path(temp_dir) / "model_RAW_ADC_NO2_W_A.pt"

        torch.save(model, model_path)

        mlflow.log_artifact(
            str(model_path),
            artifact_path="model",
        )


    ####################### Visualization Before Training #######################

    mlflow.log_figure(
        plot(data_processor, threshold=0),
        artifact_file="plots/before_training/no2_w_a_vs_lubw.png",
    )


    ####################### Prediction of Entire Dataset #######################

    predictions_all = predict(
        model,
        inputs,
        scaler,
        target_scaler,
    )


    ####################### Visualization After Training #######################

    log_prediction_plot(
        predictions_all,
        targets,
        "plots/after_training/no2_predictions_vs_lubw.png",
    )


    ####################### Visualization Test Dataset #######################

    log_prediction_plot(
        predictions_test,
        targets_test,
        "plots/test/no2_test_predictions_vs_lubw.png",
    )


    ####################### Save Predictions #######################

    results_df = pd.DataFrame({
        "NO2_W_A": inputs["NO2_W_A"],
        "NO2_predicted": predictions_all,
        "NO2_reference": targets["NO2"],
    }, index=inputs.index)

    mlflow.log_text(
        results_df.to_csv(),
        "predictions/no2_predictions.csv",
    )

    print("Training completed successfully.")