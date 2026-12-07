from dotenv import load_dotenv
import ual_nn
from app.helper import *
import torch.nn as nn
from ploters.data_plotter import plot

load_dotenv()

class UALNNWA(ual_nn.UALNeuralNetwork):
    def __init__(self, column_to_calc="RAW_ADC_NO2_W"):
        super().__init__()
        self.EPOCHS = 200
        self.MLFLOW_INFO_HIDDEN_LAYERS = 1
        neurons = 32
        self.MLFLOW_INFO_HIDDEN_LAYERS_NEURONS = [neurons]

        self.data_processor: DataProcessor = (
            DataProcessor(self.input_data_ual, self.target_data_lubw)
            .to_hourly()
            .calculate_w_a_difference(["NO2"])
            .remove_nan()
            .align_dataframes_by_time()
        )

        inputs: pd.DataFrame = self.data_processor.get_inputs()
        no2_w_a_inputs = inputs[[column_to_calc]].copy()

        self.data_processor: DataProcessor = (
            DataProcessor(no2_w_a_inputs, self.target_data_lubw)
            .to_hourly()
            .remove_nan()
            .align_dataframes_by_time()
        )

        # 5. Neural Network
        self.model = nn.Sequential(
            nn.Linear(1, neurons),
            nn.ReLU(),
            nn.Linear(neurons, 1)
        )

if __name__ == "__main__":
    network = UALNNWA("NO2_W_A")
    run_id = network.train("NO2_W_A")
    figure_w_a_difference = None
    with mlflow.start_run(run_id=run_id):
        dp_prediction = network.predict(network.data_processor.get_inputs())
        #figure_w_a_difference = plot(dp_prediction)

        figure_w_a_difference = plot(
            dp_prediction,threshold=0
        )

        mlflow.log_figure(
            figure_w_a_difference, artifact_file="plots/after_traing/trained_model_no2_w_a_difference.png"
        )
        mlflow.end_run()






    network = UALNNWA("RAW_ADC_NO2_W")
    run_id = network.train("RAW_ADC_NO2_W")
    figure_no2_w = None
    with mlflow.start_run(run_id=run_id):
        dp_prediction = network.predict(network.data_processor.get_inputs())
        #figure_no2_w = plot(dp_prediction)
        figure_no2_w = plot(
            dp_prediction,threshold=0
        )

        mlflow.log_figure(
            figure_no2_w, artifact_file="plots/after_traing/trained_model_no2_w.png"
        )
        mlflow.end_run()


    network = UALNNWA("RAW_ADC_NO2_A")
    run_id = network.train("RAW_ADC_NO2_A")
    figure_no2_a = None
    with mlflow.start_run(run_id=run_id):
        dp_prediction = network.predict(network.data_processor.get_inputs())
        #figure_no2_a = plot(dp_prediction)
        figure_no2_a = plot(
            dp_prediction,threshold=0
        )
        mlflow.log_figure(
            figure_no2_a, artifact_file="plots/after_traing/trained_model_no2_a.png"
        )
        mlflow.end_run()



    # Plot all three figures in one figure
    with mlflow.start_run(run_name="RAW_ADC_W_A_COMB"):
        mlflow.log_figure(
            figure_w_a_difference, artifact_file="plots/after_traing/traind_model_no2_w_a_difference.png"
        )
        mlflow.log_figure(
            figure_no2_w, artifact_file="plots/after_traing/traind_model_no2_w.png"
        )
        mlflow.log_figure(
            figure_no2_a, artifact_file="plots/after_traing/traind_model_no2_a.png"
        )



