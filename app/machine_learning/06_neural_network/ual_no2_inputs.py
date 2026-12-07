from dotenv import load_dotenv
import ual_nn
from app.helper import *
import mlflow
from ploters.data_plotter import plot

load_dotenv()

class UALNO2Inputs(ual_nn.UALNeuralNetwork):
    def __init__(self):
        super().__init__()

        self.data_processor: DataProcessor = (
            DataProcessor(self.input_data_ual, self.target_data_lubw)
            .to_hourly()
            .calculate_w_a_difference(["NO2"])
            .remove_nan()
            .align_dataframes_by_time()
        )

        mlflow.log_figure(
            plot(self.data_processor), artifact_file="plots/bevor_traing/data_overview_no2_all.png"
        )

        # Difference
        inputs: pd.DataFrame = self.data_processor.get_inputs()
        no2_w_a_inputs = inputs[["NO2_W_A"]].copy()
        dp_difference: DataProcessor = (
            DataProcessor(no2_w_a_inputs, self.target_data_lubw)
            .to_hourly()
            .remove_nan()
            .align_dataframes_by_time()
        )

        mlflow.log_figure(
            plot(dp_difference), artifact_file="plots/bevor_traing/data_overview_no2_w_a_difference.png"
        )

        # W
        inputs: pd.DataFrame = self.data_processor.get_inputs()
        no2_w_inputs = inputs[["RAW_ADC_NO2_W"]].copy()
        dp_w: DataProcessor = (
            DataProcessor(no2_w_inputs, self.target_data_lubw)
            .to_hourly()
            .remove_nan()
            .align_dataframes_by_time()
        )

        mlflow.log_figure(
            plot(dp_w), artifact_file="plots/bevor_traing/data_overview_no2_w.png"
        )

        # A
        inputs: pd.DataFrame = self.data_processor.get_inputs()
        no2_a_inputs = inputs[["RAW_ADC_NO2_A"]].copy()
        dp_a: DataProcessor = (
            DataProcessor(no2_a_inputs, self.target_data_lubw)
            .to_hourly()
            .remove_nan()
            .align_dataframes_by_time()
        )

        mlflow.log_figure(
            plot(dp_a), artifact_file="plots/bevor_traing/data_overview_no2_a.png"
        )


if __name__ == "__main__":
    network = UALNO2Inputs()
