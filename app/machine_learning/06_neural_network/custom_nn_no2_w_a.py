import torch
import copy
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from ual.get_config import get_config
from ual.influx.influx_db_connector import InfluxDBConnector
from ual.influx.influx_query_builder import InfluxQueryBuilder
from ual.influx.sensors import SensorSource
from pathlib import Path
from app.helper import *
from custom_ploters.data_plotter import plot
import mlflow.pytorch
from tempfile import TemporaryDirectory

load_dotenv()

####################### Hyperparameters #######################

EPOCHS = 3000
LEARNING_RATE = 0.001
PATIENCE = 150

MLFLOW_INFO_HIDDEN_LAYERS = 2
MLFLOW_INFO_HIDDEN_LAYERS_NEURONS = [64, 32]


####################### MLflow Configuration #######################

run_config: dict = get_config("custom_config/custom_nn_run_config.yaml")

mlflow_use_custom_config = run_config["mlflow_use_custom_config"]

if mlflow_use_custom_config:
    mlflow_custom_config_file = Path(
        "custom_config/custom_mlflow_config.yaml"
    )

    if mlflow_custom_config_file.is_file():
        mlflow_config: dict = get_config(
            mlflow_custom_config_file
        )

        os.environ["MLFLOW_USERNAME"] = str(
            mlflow_config["MLFLOW_USERNAME"]
        )
        os.environ["MLFLOW_PASSWORD"] = str(
            mlflow_config["MLFLOW_PASSWORD"]
        )
        os.environ["MLFLOW_URL"] = str(
            mlflow_config["MLFLOW_URL"]
        )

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

connection: InfluxDBConnector = InfluxDBConnector(
    os.getenv("INFLUX_URL"),
    os.getenv("INFLUX_TOKEN"),
    os.getenv("INFLUX_ORG"),
)

# Input data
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

input_data_ual: pd.DataFrame = connection.query_dataframe(
    inputs_query
)

# Target data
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

target_data_lubw: pd.DataFrame = connection.query_dataframe(
    target_query
)

print(target_data_lubw.head())


####################### Data Preprocessing #######################

data_processor: DataProcessor = (
    DataProcessor(input_data_ual, target_data_lubw)
    .to_hourly()
    .calculate_w_a_difference(["NO2"])
    .remove_nan()
    .align_dataframes_by_time()
)

inputs: pd.DataFrame = data_processor.get_inputs()

no2_w_a_inputs = inputs[["NO2_W_A"]].copy()

data_processor: DataProcessor = (
    DataProcessor(no2_w_a_inputs, target_data_lubw)
    .to_hourly()
    .remove_nan()
    .align_dataframes_by_time()
)


####################### Neural Network #######################

model = nn.Sequential(
    nn.Linear(1, MLFLOW_INFO_HIDDEN_LAYERS_NEURONS[0]),
    nn.LeakyReLU(negative_slope=0.01),

    nn.Linear(
        MLFLOW_INFO_HIDDEN_LAYERS_NEURONS[0],
        MLFLOW_INFO_HIDDEN_LAYERS_NEURONS[1],
    ),
    nn.LeakyReLU(negative_slope=0.01),

    nn.Linear(MLFLOW_INFO_HIDDEN_LAYERS_NEURONS[1], 1),
)


####################### MLflow Run #######################

with mlflow.start_run(
    run_name=f"{run_config['run_name']}_RAW_ADC_NO2_W_A"
) as run:

    run_id = run.info.run_id

    print("Run ID:", run_id)
    print("Run Name:", run.info.run_name)


    ####################### Dataset Splitting #######################

    # Training (70 %) and remaining data (30 %)
    inputs_train, inputs_temp, targets_train, targets_temp = (
        train_test_split(
            data_processor.get_inputs(),
            data_processor.get_targets(),
            test_size=0.3,
            shuffle=False,
        )
    )

    # Validation (15 %) and test (15 %)
    inputs_val, inputs_test, targets_val, targets_test = (
        train_test_split(
            inputs_temp,
            targets_temp,
            test_size=0.5,
            shuffle=False,
        )
    )

    # Verify that the model has exactly one input and one target
    assert inputs_train.shape[1] == 1
    assert targets_train.shape[1] == 1

    assert inputs_train.index.equals(targets_train.index)
    assert inputs_val.index.equals(targets_val.index)
    assert inputs_test.index.equals(targets_test.index)


    ####################### Standardization #######################

    scaler = StandardScaler()
    target_scaler = StandardScaler()

    # Input standardization
    X_train = scaler.fit_transform(inputs_train)
    X_val = scaler.transform(inputs_val)
    X_test = scaler.transform(inputs_test)

    # Target standardization
    y_train = target_scaler.fit_transform(targets_train)
    y_val = target_scaler.transform(targets_val)
    y_test = target_scaler.transform(targets_test)


    ####################### Convert to Tensors #######################

    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)

    y_train = torch.tensor(y_train, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)


    ####################### Dataset Information #######################

    print("Training input shape:", X_train.shape)
    print("Training target shape:", y_train.shape)

    print("Input mean:", X_train.mean().item())
    print("Input std:", X_train.std(unbiased=False).item())

    print("Target mean:", y_train.mean().item())
    print("Target std:", y_train.std(unbiased=False).item())

    print("Original target statistics:")
    print(targets_train.describe())


    ####################### Loss and Optimizer #######################

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )


    ####################### Log Parameters #######################

    mlflow.log_params({
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "optimizer": "Adam",
        "loss_function": "MSE",
        "activation_function": "LeakyReLU",
        "negative_slope": 0.01,
        "hidden_layers": MLFLOW_INFO_HIDDEN_LAYERS,
        "hidden_layers_neurons": MLFLOW_INFO_HIDDEN_LAYERS_NEURONS,
        "input_features": "NO2_W_A",
        "input_scaler": "StandardScaler",
        "target_scaler": "StandardScaler",
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
        "batch_size": len(X_train),
        "shuffle": False,
    })


    ####################### Training #######################

    best_val_loss = float("inf")
    best_weights = None
    best_epoch = 0
    counter = 0

    for epoch in range(EPOCHS):

        # Training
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

            val_loss = criterion(
                val_predictions,
                y_val,
            )

        train_loss_value = loss.item()
        val_loss_value = val_loss.item()

        # Log metrics
        mlflow.log_metrics(
            {
                "train_loss": train_loss_value,
                "val_loss": val_loss_value,
            },
            step=epoch + 1,
        )

        # Early stopping
        if val_loss_value < best_val_loss:

            best_val_loss = val_loss_value

            best_weights = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = epoch + 1

            counter = 0

        else:
            counter += 1

        # Print training progress
        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch {epoch + 1} | "
                f"Train Loss: {train_loss_value:.6f} | "
                f"Val Loss: {val_loss_value:.6f}"
            )

        # Stop training
        if counter >= PATIENCE:

            print(
                f"Early stopping at epoch {epoch + 1}"
            )

            break


    ####################### Restore Best Model #######################

    if best_weights is None:
        raise RuntimeError(
            "Training failed: No valid model weights found."
        )

    model.load_state_dict(best_weights)

    model.eval()

    mlflow.log_metrics({
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "trained_epochs": epoch + 1,
    })

    print("Best epoch:", best_epoch)
    print("Best validation loss:", best_val_loss)


    ####################### Test Predictions #######################

    with torch.no_grad():

        predictions_scaled = model(X_test).numpy()

    # Inverse target standardization
    predictions = target_scaler.inverse_transform(
        predictions_scaled
    ).flatten()

    actual = targets_test.to_numpy().flatten()


    ####################### Evaluation #######################

    mae = mean_absolute_error(actual, predictions)

    rmse = np.sqrt(
        mean_squared_error(actual, predictions)
    )

    r2 = r2_score(actual, predictions)

    mlflow.log_metrics({
        "test_mae": mae,
        "test_rmse": rmse,
        "test_r2": r2,
    })

    print("\nTest results:")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²:   {r2:.4f}")


    ####################### Baseline Evaluation #######################

    baseline_predictions = np.full(
        len(actual),
        targets_train.iloc[:, 0].mean(),
    )

    baseline_mae = mean_absolute_error(
        actual,
        baseline_predictions,
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(
            actual,
            baseline_predictions,
        )
    )

    baseline_r2 = r2_score(
        actual,
        baseline_predictions,
    )

    mlflow.log_metrics({
        "baseline_test_mae": baseline_mae,
        "baseline_test_rmse": baseline_rmse,
        "baseline_test_r2": baseline_r2,
    })

    print("\nBaseline results:")
    print(f"MAE:  {baseline_mae:.4f}")
    print(f"RMSE: {baseline_rmse:.4f}")
    print(f"R²:   {baseline_r2:.4f}")




    ####################### Save Model to MLflow #######################
    with TemporaryDirectory() as temp_dir:
        model_path = Path(temp_dir) / "model_RAW_ADC_NO2_W_A.pt"
        torch.save(model, model_path)
        mlflow.log_artifact(
            str(model_path),
            artifact_path="model",
        )





    ####################### Visualization Before Training #######################

    figure = plot(
        data_processor,
        threshold=0,
    )

    mlflow.log_figure(
        figure,
        artifact_file=(
            "plots/before_training/"
            "no2_w_a_inputs_vs_target_data_lubw.png"
        ),
    )


    ####################### Prediction of Entire Dataset #######################

    prediction_inputs = (
        data_processor.get_inputs().copy()
    )

    prediction_targets = (
        data_processor.get_targets().copy()
    )

    # Input standardization
    X_all = scaler.transform(prediction_inputs)

    X_all = torch.tensor(
        X_all,
        dtype=torch.float32,
    )

    # Model inference
    model.eval()

    with torch.no_grad():

        predictions_all_scaled = model(X_all).numpy()

    # Inverse target standardization
    predictions_all = target_scaler.inverse_transform(
        predictions_all_scaled
    ).flatten()

    # Create prediction DataFrame
    predictions_df = pd.DataFrame(
        predictions_all,
        index=prediction_inputs.index,
        columns=prediction_targets.columns,
    )


    ####################### Visualization After Training #######################

    data_processor_predictions: DataProcessor = (
        DataProcessor(
            predictions_df,
            prediction_targets,
        )
        .remove_nan()
        .align_dataframes_by_time()
    )

    figure = plot(
        data_processor_predictions,
        threshold=-100,
    )

    mlflow.log_figure(
        figure,
        artifact_file=(
            "plots/after_training/"
            "no2_predictions_vs_target_data_lubw.png"
        ),
    )


    ####################### Visualization Test Dataset #######################

    test_predictions_df = pd.DataFrame(
        predictions,
        index=inputs_test.index,
        columns=targets_test.columns,
    )

    data_processor_test: DataProcessor = (
        DataProcessor(
            test_predictions_df,
            targets_test,
        )
        .remove_nan()
        .align_dataframes_by_time()
    )

    figure = plot(
        data_processor_test,
        threshold=0,
    )

    mlflow.log_figure(
        figure,
        artifact_file=(
            "plots/test/"
            "no2_test_predictions_vs_target_data_lubw.png"
        ),
    )


    ####################### Save Predictions #######################

    results_df = pd.DataFrame(
        {
            "NO2_W_A": prediction_inputs["NO2_W_A"],
            "NO2_predicted": predictions_all,
            "NO2_reference": prediction_targets.iloc[:, 0],
        },
        index=prediction_inputs.index,
    )

    mlflow.log_text(
        results_df.to_csv(index=True),
        "predictions/no2_predictions.csv",
    )

    print("\nTraining completed successfully.")