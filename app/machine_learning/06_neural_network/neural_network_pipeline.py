import os
import copy
import tempfile
from pathlib import Path
import torch
from torch import nn
from dotenv import load_dotenv
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from ual.get_config import get_config
from ual.influx.influx_db_connector import InfluxDBConnector
from ual.influx.influx_query_builder import InfluxQueryBuilder
from ual.influx.sensors import SensorSource
from app.helper import *

load_dotenv()

class NeuralNetworkRegressor:

    HIDDEN_LAYERS = 4
    HIDDEN_LAYERS_NEURONS = [64, 32,16, 8]

    def __init__(
        self,
        epochs=3000,
        learning_rate=0.001,
        patience=150,
        validation_size=0.15,
        random_seed=42,
    ):
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.patience = patience
        self.validation_size = validation_size
        self.random_seed = random_seed

        self.input_scaler = StandardScaler()
        self.target_scaler = StandardScaler()

        self.model = None
        self.input_columns = None
        self.target_columns = None

        self.best_epoch = 0
        self.best_val_loss = float("inf")
        self.completed_epochs = 0

        self.train_samples = 0
        self.validation_samples = 0

        self.history = []


    def fit(self, X, y):
        # Reproducibility
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)

        self.input_columns = X.columns.tolist()
        self.target_columns = y.columns.tolist()

        self.best_epoch = 0
        self.best_val_loss = float("inf")
        self.completed_epochs = 0
        self.history = []

        # ----------------------------------------------------
        # Internal validation split by weeks
        # ----------------------------------------------------
        groups = X.index.to_period("W")

        validation_splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=self.validation_size,
            random_state=self.random_seed,
        )

        train_index, val_index = next(
            validation_splitter.split(X, y, groups=groups)
        )

        X_train = X.iloc[train_index]
        X_val = X.iloc[val_index]

        y_train = y.iloc[train_index]
        y_val = y.iloc[val_index]

        self.train_samples = len(X_train)
        self.validation_samples = len(X_val)

        X_train_scaled = self.input_scaler.fit_transform(X_train)
        X_val_scaled = self.input_scaler.transform(X_val)
        y_train_scaled = self.target_scaler.fit_transform(y_train)
        y_val_scaled = self.target_scaler.transform(y_val)

        X_train_tensor = torch.tensor(
            X_train_scaled,
            dtype=torch.float32,
        )
        X_val_tensor = torch.tensor(
            X_val_scaled,
            dtype=torch.float32,
        )
        y_train_tensor = torch.tensor(
            y_train_scaled,
            dtype=torch.float32,
        )
        y_val_tensor = torch.tensor(
            y_val_scaled,
            dtype=torch.float32,
        )
        # ----------------------------------------------------
        # Neural network architecture
        # ----------------------------------------------------
        number_of_inputs = X_train.shape[1]
        number_of_outputs = y_train.shape[1]

        '''
        self.model = nn.Sequential(
            nn.Linear(number_of_inputs, 64),
            nn.LeakyReLU(0.01),

            nn.Linear(64, 32),
            nn.LeakyReLU(0.01),

            nn.Linear(32, number_of_outputs),
        )
        '''




        layers = []
        input_size = number_of_inputs
        for i in range(self.HIDDEN_LAYERS):
            layers.append(nn.Linear(input_size, self.HIDDEN_LAYERS_NEURONS[i]))
            layers.append(nn.LeakyReLU(negative_slope=0.01))
            input_size = self.HIDDEN_LAYERS_NEURONS[i]

        layers.append(nn.Linear(input_size, number_of_outputs))
        self.model = nn.Sequential(*layers)



        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
        )

        loss_function = nn.MSELoss()

        best_model_state = None
        epochs_without_improvement = 0

        print("\n--- Neural Network Training ---")
        print("Number of inputs:", number_of_inputs)
        print("Number of outputs:", number_of_outputs)
        print("Training samples:", self.train_samples)
        print("Validation samples:", self.validation_samples)

        for epoch in range(self.epochs):
            self.model.train()
            optimizer.zero_grad()
            predictions = self.model(X_train_tensor)
            train_loss = loss_function(
                predictions,
                y_train_tensor,
            )
            train_loss.backward()
            optimizer.step()

            # Validation
            self.model.eval()

            with torch.no_grad():
                val_predictions = self.model(X_val_tensor)
                val_loss = loss_function(
                    val_predictions,
                    y_val_tensor,
                )

            train_loss_value = train_loss.item()
            val_loss_value = val_loss.item()
            self.completed_epochs = epoch + 1

            # Store loss history every 50 epochs
            if (epoch + 1) % 50 == 0 or epoch == 0:
                self.history.append(
                    {
                        "epoch": epoch + 1,
                        "train_loss": train_loss_value,
                        "val_loss": val_loss_value,
                    }
                )

            # Print progress
            if (epoch + 1) % 100 == 0 or epoch == 0:
                print(
                    f"Epoch {epoch + 1}/{self.epochs} | "
                    f"Train Loss: {train_loss_value:.6f} | "
                    f"Validation Loss: {val_loss_value:.6f}"
                )
            # ------------------------------------------------
            # Early stopping
            # -----------------------------------------------_
            if val_loss_value < self.best_val_loss:
                self.best_val_loss = val_loss_value
                self.best_epoch = epoch + 1
                best_model_state = copy.deepcopy(
                    self.model.state_dict()
                )
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= self.patience:
                print(
                    f"Early stopping at epoch {epoch + 1}"
                )
                break

        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        print("\nTraining completed")
        print("Best epoch:", self.best_epoch)
        print("Best validation loss:", self.best_val_loss)
        return self


    def predict(self, X):
        if self.model is None:
            raise RuntimeError(
                "The neural network has not been trained."
            )
        X = X[self.input_columns]
        X_scaled = self.input_scaler.transform(X)
        X_tensor = torch.tensor(
            X_scaled,
            dtype=torch.float32,
        )
        self.model.eval()

        with torch.no_grad():
            predictions_scaled = self.model(X_tensor)
        predictions = self.target_scaler.inverse_transform(
            predictions_scaled.cpu().numpy()
        )
        return predictions


    def save(self, model_path):
        torch.save(
            {
                "model": self.model,
                "input_scaler": self.input_scaler,
                "target_scaler": self.target_scaler,
                "input_columns": self.input_columns,
                "target_columns": self.target_columns,
            },
            model_path,
        )


def main():

    run_config: dict = get_config("run_config.yaml")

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

    # Input query
    inputs_query: str = (
        InfluxQueryBuilder()
        .set_bucket(ual_source.get_bucket())
        .set_range(
            run_config["start_time"],
            run_config["stop_time"],
        )
        .set_topic(ual_source.get_sensor())
        .set_fields(run_config["inputs"])
        .build()
    )

    input_data: pd.DataFrame = connection.query_dataframe(
        inputs_query
    )

    # Target query
    target_query: str = (
        InfluxQueryBuilder()
        .set_bucket(lubw_source.get_bucket())
        .set_range(
            run_config["start_time"],
            run_config["stop_time"],
        )
        .set_topic(lubw_source.get_sensor())
        .set_fields(run_config["targets"])
        .build()
    )

    target_data: pd.DataFrame = connection.query_dataframe(
        target_query
    )

    # --------------------------------------------------------
    # Clean and prepare data
    # 60-minute time spans
    # --------------------------------------------------------

    data_processor: DataProcessor = (
        DataProcessor(input_data, target_data)
        .to_hourly()
        .remove_nan()
        .calculate_w_a_difference(["NO", "NO2", "O3"])
        .align_dataframes_by_time()
    )

    # --------------------------------------------------------
    # Remove negative NO2 reference values
    # --------------------------------------------------------
    valid_mask = data_processor.get_targets()["NO2"] >= 0
    samples_before_filtering = len(valid_mask)
    removed_negative_samples = int(
        (~valid_mask).sum()
    )
    data_processor.inputs = (
        data_processor.get_inputs().loc[valid_mask]
    )
    data_processor.targets = (
        data_processor.get_targets().loc[valid_mask]
    )

    print("\n--- Data Filtering ---")
    print("Samples before filtering:", samples_before_filtering)
    print("Removed negative samples:", removed_negative_samples)
    print("Samples after filtering:", len(data_processor.get_targets()))

    # Get cleaned data
    inputs = data_processor.get_inputs()
    targets = data_processor.get_targets()

    if len(targets.columns) != 1:
        raise ValueError(
            "This implementation expects exactly one target."
        )
    if inputs.empty or targets.empty:
        raise ValueError(
            "No valid data available after preprocessing."
        )

    # --------------------------------------------------------
    # Train-test split by calendar weeks
    # --------------------------------------------------------
    groups = targets.index.to_period("W")
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42,
    )
    train_index, test_index = next(
        splitter.split(
            inputs,
            targets,
            groups=groups,
        )
    )
    inputs_train = inputs.iloc[train_index]
    inputs_test = inputs.iloc[test_index]

    targets_train = targets.iloc[train_index]
    targets_test = targets.iloc[test_index]

    # Sort chronologically
    inputs_train = inputs_train.sort_index()
    targets_train = targets_train.sort_index()

    inputs_test = inputs_test.sort_index()
    targets_test = targets_test.sort_index()

    # --------------------------------------------------------
    # Dataset information
    # --------------------------------------------------------

    print("\n--- Dataset Information ---")
    print("Total samples:", len(targets))
    print("Training pool samples:", len(targets_train))
    print("Test samples:", len(targets_test))

    print("Number of inputs:", inputs.shape[1])
    print("Input columns:", inputs.columns.tolist())

    print("Training start:", targets_train.index.min())
    print("Training end:", targets_train.index.max())

    print("Test start:", targets_test.index.min())
    print("Test end:", targets_test.index.max())

    print("Total weeks:", groups.nunique())
    print("Training weeks:", groups[train_index].nunique())
    print("Test weeks:", groups[test_index].nunique())

    print("\n--- Test Ground Truth ---")
    print(targets_test.describe())

    # --------------------------------------------------------
    # Choose model
    # --------------------------------------------------------

    regressors: dict = {
        "NeuralNetworkRegressor": NeuralNetworkRegressor(
            epochs=3000,
            learning_rate=0.001,
            patience=150,
            validation_size=0.15,
            random_seed=42,
        ),
    }

    # --------------------------------------------------------
    # Train and evaluate
    # --------------------------------------------------------

    all_predictions: dict = {
        "ground_truth": targets_test.values.flatten().tolist()
    }

    all_metrics: dict = {}

    for name, regressor in regressors.items():
        all_predictions[name] = train_and_predict(
            regressor,
            inputs_train,
            targets_train,
            inputs_test,
        )
        all_metrics[name] = evaluate(
            targets_test,
            all_predictions[name],
            inputs_test,
        )

        print(f"\n--- {name} Evaluation ---")
        for metric, value in all_metrics[name].items():
            print(f"{metric}: {value}")


    setup_mlflow(run_config)
    with mlflow.start_run(
        run_name=f"{run_config['run_name']}_NeuralNetwork"
    ):
        # Save model and metrics in nested run
        for name, regressor in regressors.items():
            with mlflow.start_run(
                run_name=name,
                nested=True,
            ):
                # Evaluation metrics
                mlflow.log_metrics(
                    all_metrics[name]
                )
                # Training parameters
                mlflow.log_params(
                    {
                        "epochs": regressor.epochs,
                        "learning_rate": regressor.learning_rate,
                        "patience": regressor.patience,
                        "optimizer": "Adam",
                        "loss_function": "MSELoss",
                        "activation": "LeakyReLU",
                        "negative_slope": 0.01,
                        #"hidden_layer_1": 64,
                        #"hidden_layer_2": 32,

                        # Dynamic network architecture
                        "hidden_layers": regressor.HIDDEN_LAYERS,
                        **{
                            f"hidden_layer_{i + 1}": regressor.HIDDEN_LAYERS_NEURONS[i]
                            for i in range(regressor.HIDDEN_LAYERS)
                        },

                        "time_span_minutes": 60,
                        "test_size": 0.2,
                        "validation_size": regressor.validation_size,

                        "split_method": "GroupShuffleSplit",
                        "validation_split_method": "GroupShuffleSplit",
                        "group_frequency": "W",
                        "split_random_state": 42,
                        "random_seed": regressor.random_seed,

                        "negative_targets_removed": True,
                        "removed_negative_samples": removed_negative_samples,

                        "number_of_inputs": inputs_train.shape[1],
                        "number_of_targets": targets_train.shape[1],

                        "total_samples": len(targets),
                        "training_pool_samples": len(targets_train),
                        "train_samples": regressor.train_samples,
                        "validation_samples": regressor.validation_samples,
                        "test_samples": len(targets_test),

                        "training_weeks": groups[train_index].nunique(),
                        "test_weeks": groups[test_index].nunique(),

                        "test_start": str(targets_test.index.min()),
                        "test_end": str(targets_test.index.max()),
                    }
                )
                # Training results
                mlflow.log_metrics(
                    {
                        "best_epoch": regressor.best_epoch,
                        "best_val_loss": regressor.best_val_loss,
                        "completed_epochs": regressor.completed_epochs,
                    }
                )
                # Save loss history
                mlflow.log_dict(
                    {"history": regressor.history},
                    artifact_file="loss_history.json",
                )
                # Save PyTorch model and scalers
                with tempfile.TemporaryDirectory() as temp_dir:

                    model_path = (
                        Path(temp_dir)
                        / "model_NeuralNetwork.pt"
                    )

                    regressor.save(model_path)

                    mlflow.log_artifact(
                        str(model_path),
                        artifact_path="model",
                    )


        figure = plot_data(data_processor)
        mlflow.log_figure(
            figure,
            artifact_file="train_data_overview.png",
        )
        plt.close(figure)
        figure = plot_metrics(all_metrics)
        mlflow.log_figure(
            figure,
            artifact_file="metrics_overview.png",
        )
        plt.close(figure)
        figure = plot_predictions(
            all_predictions,
            run_config,
            targets_test.index,
        )
        mlflow.log_figure(
            figure,
            artifact_file="predictions_overview.png",
        )
        plt.close(figure)

        # Save configuration
        mlflow.log_dict(
            run_config,
            artifact_file="run_config.yaml",
        )

    print("\nTraining and MLflow logging completed.")

if __name__ == "__main__":

    main()