from dotenv import load_dotenv
import ual_neural_network
import copy
from sklearn.preprocessing import StandardScaler
from app.helper import *
import mlflow
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn

load_dotenv()

class UALNeuralNetworkNo2WA(ual_neural_network.UALNeuralNetwork):
    def __init__(self):
        super().__init__()
        self.EPOCHS = 200
        self.MLFLOW_INFO_HIDDEN_LAYERS = 1
        self.MLFLOW_INFO_HIDDEN_LAYERS_NEURONS = [32]

        self.data_processor: DataProcessor = (
            DataProcessor(self.input_data_ual, self.target_data_lubw)
            .to_hourly()
            # .calculate_w_a_difference(["NO2"])
            .remove_nan()
            .align_dataframes_by_time()
        )


        # 5. Neural Network
        self.model = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

if __name__ == "__main__":
    network = UALNeuralNetworkNo2WA()
    network.run()
