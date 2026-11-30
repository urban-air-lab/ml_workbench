from dotenv import load_dotenv
import copy
from matplotlib.dates import DateFormatter, HourLocator
from mlflow.models import infer_signature
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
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

    #TODO: Refractoring: Move the plot_me function to a separate utility module for better code organization and reusability.
    def plot_me(self, data_processor: DataProcessor) -> plt.Figure:
        inputs: pd.DataFrame = data_processor.get_inputs()
        targets: pd.DataFrame = data_processor.get_targets()

        end_time = inputs.index.union(targets.index).max()
        if pd.notna(end_time):
            start_time = end_time - pd.Timedelta(weeks=1)
            inputs = inputs.loc[inputs.index >= start_time]
            targets = targets.loc[targets.index >= start_time]

        figure, input_axis = plt.subplots(figsize=(22, 6), layout="constrained")
        target_axis = input_axis.twinx()
        input_colors = plt.get_cmap("tab10").colors
        input_axis.set_prop_cycle(color=input_colors[:1] + input_colors[2:])

        for name, values in inputs.items():
            input_axis.plot(values.index, values, label=name)
        for name, values in targets.items():
            target_axis.plot(
                values.index, values, color="orange", linestyle="--", label=name
            )

        input_axis.set(xlabel="Zeit", ylabel="Inputs")
        if pd.notna(end_time):
            input_axis.set_xlim(start_time, end_time)
            input_axis.xaxis.set_major_locator(
                HourLocator(byhour=range(0, 24, 2), tz=end_time.tz)
            )
            input_axis.xaxis.set_major_formatter(
                DateFormatter("%d.%m. %H:%M", tz=end_time.tz)
            )
        target_axis.set_ylabel("Targets")
        input_axis.grid(alpha=0.25)
        input_axis.legend(loc="upper left")
        target_axis.legend(loc="upper right")
        input_axis.tick_params(axis="x", labelrotation=90, labelsize=8)
        return figure


    def run(self):
        # check data_processor is not None
        # check model is not None

        with mlflow.start_run(run_name=self.run_config["run_name"]):

            mlflow.log_figure(
                plot_data(self.data_processor), artifact_file="plots/data_overview_bevor_training.png"
            )

            mlflow.log_figure(
                self.plot_me(self.data_processor), artifact_file="plots/data_overview_bevor_trainng_joined.png"
            )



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

            print(f"MAE:  {mae:.4f}")
            print(f"RMSE: {rmse:.4f}")
            print(f"R²:   {r2:.4f}")
