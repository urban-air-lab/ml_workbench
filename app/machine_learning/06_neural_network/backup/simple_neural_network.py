from dotenv import load_dotenv
import copy
from sklearn.preprocessing import StandardScaler
from ual.get_config import get_config
from ual.influx.influx_db_connector import InfluxDBConnector
from ual.influx.influx_query_builder import InfluxQueryBuilder
from ual.influx.sensors import SensorSource
from pathlib import Path
from app.helper import *

from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn

load_dotenv()

def main():

    run_config: dict = get_config("../config/run_config.yaml")
    mlflow_use_custom_config = run_config["mlflow_use_custom_config"]
    if mlflow_use_custom_config:
        mlflow_custom_config_file = Path("../config/mlflow_custom_config.yaml")
        if mlflow_custom_config_file.is_file():
            mlflow_config: dict = get_config(mlflow_custom_config_file)
            os.environ["MLFLOW_USERNAME"] = str(mlflow_config["MLFLOW_USERNAME"])
            os.environ["MLFLOW_PASSWORD"] = str(mlflow_config["MLFLOW_PASSWORD"])
            os.environ["MLFLOW_URL"] = str(mlflow_config["MLFLOW_URL"])


    setup_mlflow(run_config)




    # load data from influx
    ual_source = SensorSource.from_strings(
        bucket=run_config["ual_bucket"], sensor=run_config["ual_sensor"]
    )
    lubw_source = SensorSource.from_strings(
        bucket=run_config["lubw_bucket"], sensor=run_config["lubw_sensor"]
    )

    connection: InfluxDBConnector = InfluxDBConnector(
        os.getenv("INFLUX_URL"), os.getenv("INFLUX_TOKEN"), os.getenv("INFLUX_ORG")
    )

    inputs_query: str = (
        InfluxQueryBuilder()
        .set_bucket(ual_source.get_bucket())
        .set_range(run_config["start_time"], run_config["stop_time"])
        .set_topic(ual_source.get_sensor())
        .set_fields(run_config["inputs"])
        .build()
    )
    input_data_ual: pd.DataFrame = connection.query_dataframe(inputs_query)

    target_query: str = (
        InfluxQueryBuilder()
        .set_bucket(lubw_source.get_bucket())
        .set_range(run_config["start_time"], run_config["stop_time"])
        .set_topic(lubw_source.get_sensor())
        .set_fields(run_config["targets"])
        .build()
    )
    target_data_lubw: pd.DataFrame = connection.query_dataframe(target_query)


    data_processor: DataProcessor = (
        DataProcessor(input_data_ual, target_data_lubw)
        .to_hourly()
        .remove_nan()
        .calculate_w_a_difference(["NO2"])
        .align_dataframes_by_time()
    )

    with mlflow.start_run(run_name=run_config["run_name"]):

        mlflow.log_figure(
            plot_data(data_processor), artifact_file="plots/data_overview_bevor_training.png"
        )

        # create train and test set
        # 1. Training (70 %) und Rest (30 %)
        inputs_train, inputs_temp, targets_train, targets_temp = train_test_split(
            data_processor.get_inputs(),
            data_processor.get_targets(),
            test_size=0.3,
            shuffle=False,
        )

        # 2. Rest auf Validation (15 %) und Test (15 %) aufteilen
        inputs_val, inputs_test, targets_val, targets_test = train_test_split(
            inputs_temp,
            targets_temp,
            test_size=0.5,
            shuffle=False,
        )

        # 3. Scaling
        scaler = StandardScaler()
        X_train = scaler.fit_transform(inputs_train)
        X_val = scaler.transform(inputs_val)
        X_test = scaler.transform(inputs_test)

        # 4. Convert to tensors
        X_train = torch.tensor(X_train, dtype=torch.float32)
        X_val = torch.tensor(X_val, dtype=torch.float32)
        X_test = torch.tensor(X_test, dtype=torch.float32)
        y_train = torch.tensor(
            np.asarray(targets_train).reshape(-1, 1), dtype=torch.float32
        )
        y_val = torch.tensor(
            np.asarray(targets_val).reshape(-1, 1), dtype=torch.float32
        )
        y_test = torch.tensor(
            np.asarray(targets_test).reshape(-1, 1), dtype=torch.float32
        )

        #print(X_train.shape[1])

        # 5. Neural Network
        model = nn.Sequential(
            nn.Linear(X_train.shape[1], 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

        # 6. Loss and Optimizer
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        epochs = 200
        patience = 15

        mlflow.log_params({
            "learning_rate": 0.001,
            "epochs": epochs,
            "patience": patience,
            "optimizer": "Adam",
            "loss_function": "MSE",
            "hidden_layers": 2,
            "hidden_neurons": "32,16",
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "test_samples": len(X_test),
        })

        # 7. Training
        best_val_loss = float("inf")
        best_weights = None
        #patience = 15
        counter = 0
        best_epoch = 0

        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            predictions = model(X_train)
            loss = criterion(predictions, y_train)
            loss.backward()
            optimizer.step()

            # Validation
            model.eval()
            with torch.no_grad():
                val_predictions = model(X_val)
                val_loss = criterion(val_predictions, y_val)

                # Log metrics to MLflow
                mlflow.log_metrics(
                    {
                        "train_loss": loss.item(),
                        "val_loss": val_loss.item(),
                    },
                    step=epoch + 1,
                )

                # Early Stopping
                if val_loss.item() < best_val_loss:
                    best_val_loss = val_loss.item()
                    best_weights = copy.deepcopy(model.state_dict())
                    best_epoch = epoch + 1
                    counter = 0
                else:
                    counter += 1
                if (epoch + 1) % 10 == 0:
                    print(
                        f"Epoch {epoch + 1} | "
                        f"Train Loss: {loss.item():.4f} | "
                        f"Val Loss: {val_loss.item():.4f}"
                    )

                if counter >= patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break



        # 8. Restore best model
        model.load_state_dict(best_weights)

        # Log final metrics
        mlflow.log_metrics({
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
        })




        model.eval()

        with torch.no_grad():
            predictions = model(X_test).numpy().flatten()

        actual = y_test.numpy().flatten()

        mae = mean_absolute_error(actual, predictions)
        rmse = np.sqrt(mean_squared_error(actual, predictions))
        r2 = r2_score(actual, predictions)

        mlflow.log_metrics({
            "test_mae": mae,
            "test_rmse": rmse,
            "test_r2": r2,
        })

        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R²:   {r2:.4f}")







    # choose models
    #regressors: dict = {"RandomForestRegressor": RandomForestRegressor()}

    '''
    # push models, metrics and plots to mlflow
    setup_mlflow(run_config)
    model_signature: ModelSignature = infer_signature(inputs_train, targets_train)
    with mlflow.start_run(run_name=run_config["run_name"]):
        for name, regressor in regressors.items():
            log_run(name, regressor, all_metrics[name], model_signature)

        mlflow.log_figure(
            plot_data(data_processor), artifact_file="train_data_overview.png"
        )
        mlflow.log_figure(
            plot_metrics(all_metrics), artifact_file="metrics_overview.png"
        )
        mlflow.log_figure(
            plot_predictions(all_predictions, run_config, targets_test.index),
            artifact_file="predictions_overview.png",
        )
        mlflow.log_dict(run_config, artifact_file="run_config.yaml")
    '''

if __name__ == "__main__":
    main()