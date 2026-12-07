import copy
from sklearn.preprocessing import StandardScaler
from ual.get_config import get_config
from ual.influx.influx_db_connector import InfluxDBConnector
from ual.influx.influx_query_builder import InfluxQueryBuilder
from ual.influx.sensors import SensorSource
from pathlib import Path
from app.helper import *
import mlflow
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn

class UALNeuralNetwork:
    run_config = None
    input_data_ual = None
    target_data_lubw = None
    data_processor = None
    model = None
    EPOHS = 200
    MLFLOW_INFO_HIDDEN_LAYERS = 1
    MLFLOW_INFO_HIDDEN_LAYERS_NEURONS = [16]

    def __init__(self):
        self.run_config: dict = get_config("config/run_config.yaml")
        mlflow_use_custom_config = self.run_config["mlflow_use_custom_config"]
        if mlflow_use_custom_config:
            mlflow_custom_config_file = Path("config/mlflow_custom_config.yaml")
            if mlflow_custom_config_file.is_file():
                mlflow_config: dict = get_config(mlflow_custom_config_file)
                os.environ["MLFLOW_USERNAME"] = str(mlflow_config["MLFLOW_USERNAME"])
                os.environ["MLFLOW_PASSWORD"] = str(mlflow_config["MLFLOW_PASSWORD"])
                os.environ["MLFLOW_URL"] = str(mlflow_config["MLFLOW_URL"])

        setup_mlflow(self.run_config)

        # load data from influx
        ual_source = SensorSource.from_strings(
            bucket=self.run_config["ual_bucket"], sensor=self.run_config["ual_sensor"]
        )
        lubw_source = SensorSource.from_strings(
            bucket=self.run_config["lubw_bucket"], sensor=self.run_config["lubw_sensor"]
        )

        connection: InfluxDBConnector = InfluxDBConnector(
            os.getenv("INFLUX_URL"), os.getenv("INFLUX_TOKEN"), os.getenv("INFLUX_ORG")
        )

        inputs_query: str = (
            InfluxQueryBuilder()
            .set_bucket(ual_source.get_bucket())
            .set_range(self.run_config["start_time"], self.run_config["stop_time"])
            .set_topic(ual_source.get_sensor())
            .set_fields(self.run_config["inputs"])
            .build()
        )
        self.input_data_ual: pd.DataFrame = connection.query_dataframe(inputs_query)

        target_query: str = (
            InfluxQueryBuilder()
            .set_bucket(lubw_source.get_bucket())
            .set_range(self.run_config["start_time"], self.run_config["stop_time"])
            .set_topic(lubw_source.get_sensor())
            .set_fields(self.run_config["targets"])
            .build()
        )
        self.target_data_lubw: pd.DataFrame = connection.query_dataframe(target_query)


    def train(self, addition_run_name: str = ""):
        with mlflow.start_run(
                run_name=f"{self.run_config['run_name']}_{addition_run_name}"
        ) as run:
            run_id = run.info.run_id

            # create train and test set
            # 1. Training (70 %) und Rest (30 %)
            inputs_train, inputs_temp, targets_train, targets_temp = train_test_split(
                self.data_processor.get_inputs(),
                self.data_processor.get_targets(),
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
            self.scaler = StandardScaler()
            X_train = self.scaler.fit_transform(inputs_train)
            X_val = self.scaler.transform(inputs_val)
            X_test = self.scaler.transform(inputs_test)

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

            # 6. Loss and Optimizer
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

            patience = 15

            mlflow.log_params({
                "learning_rate": 0.001,
                "epochs": self.EPOCHS,
                "patience": patience,
                "optimizer": "Adam",
                "loss_function": "MSE",
                "hidden_layers": self.MLFLOW_INFO_HIDDEN_LAYERS,
                "hidden_layers_neurons": self.MLFLOW_INFO_HIDDEN_LAYERS_NEURONS,
                "train_samples": len(X_train),
                "val_samples": len(X_val),
                "test_samples": len(X_test),
            })

            # 7. Training
            best_val_loss = float("inf")
            best_weights = None
            # patience = 15
            counter = 0
            best_epoch = 0

            for epoch in range(self.EPOCHS):
                self.model.train()
                optimizer.zero_grad()
                predictions = self.model(X_train)
                loss = criterion(predictions, y_train)
                loss.backward()
                optimizer.step()

                # Validation
                self.model.eval()
                with torch.no_grad():
                    val_predictions = self.model(X_val)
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
                        best_weights = copy.deepcopy(self.model.state_dict())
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
            self.model.load_state_dict(best_weights)

            # Log final metrics
            mlflow.log_metrics({
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
            })

            self.model.eval()

            with torch.no_grad():
                predictions = self.model(X_test).numpy().flatten()

            actual = y_test.numpy().flatten()

            mae = mean_absolute_error(actual, predictions)
            rmse = np.sqrt(mean_squared_error(actual, predictions))
            r2 = r2_score(actual, predictions)

            mlflow.log_metrics({
                "test_mae": mae,
                "test_rmse": rmse,
                "test_r2": r2,
            })

        return run_id

    def predict(self, input_data: pd.DataFrame) -> DataProcessor:
        if self.model is None:
            raise ValueError("Model has not been initialized.")

        if self.data_processor is None:
            raise ValueError("Data processor has not been initialized.")

        if not hasattr(self, "scaler"):
            raise ValueError("Model has not been trained yet.")

        # Use the scaler fitted during training
        scaled_input = self.scaler.transform(input_data)

        # Convert to tensor
        input_tensor = torch.tensor(
            scaled_input,
            dtype=torch.float32
        )

        # Make predictions
        self.model.eval()

        with torch.no_grad():
            predictions = self.model(input_tensor).numpy().flatten()

        #target_data_lubw = None
        #data_processor = None

        predictions = pd.DataFrame(
            predictions,
            index=input_data.index,
            columns=["predictions"]
        )

        return DataProcessor(self.data_processor.targets,predictions)