import numpy as np
import json

# nnfs.init()

i = np.random.rand(4,3)

target = np.array([
    [0 ,1, 0],
    [1, 0, 0],
    [0, 0, 1],
    [0 ,0, 1]
])

class layer_dense:
    learning_rate = 0.1
    def __init__(self, n_inputs, n_neurons):
        self.weights = np.random.randn(n_inputs, n_neurons) * np.sqrt(2 / n_inputs)
        self.biases = np.zeros((1, n_neurons))

    def forward(self, inputs):
        self.inputs = inputs
        self.output = inputs @ self.weights + self.biases
        return self.output
    def backward(self, d_values):
        self.d_weights = self.inputs.T @ d_values
        self.d_biases = np.sum(d_values, axis=0, keepdims=True)
        self.d_inputs = d_values @ self.weights.T

        return self.d_inputs
    def update_weights(self, dl_dw, dl_db):
        self.weights -= self.learning_rate * dl_dw
        self.biases -= self.learning_rate * dl_db

class test_layer_dense:
    learning_rate = 0.0003
    def __init__(self, n_inputs, n_neurons, index):
        with open("weights.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        with open("biases.json", "r", encoding="utf-8") as f:
            data2 = json.load(f)
        self.weights = data[index]
        self.biases = data2[index]

    def forward(self, inputs):
        self.inputs = inputs
        self.output = inputs @ self.weights + self.biases
        return self.output
    def b_calc(self, d_values):
        self.d_weights = self.inputs.T @ d_values
        self.d_biases = np.sum(d_values, axis=0, keepdims=True)
        self.d_inputs = d_values @ self.weights.T

        return self.d_inputs
    def update_weights(self, dl_dw, dl_db):
        self.weights -= self.learning_rate * dl_dw
        self.biases -= self.learning_rate * dl_db

class Activation_ReLU:
    def forward(self, i):
        self.inputs = i
        output = np.maximum(0, i)
        return output
    def backward(self, d_values):
        d_inputs = d_values.copy()

        d_inputs[self.inputs <= 0] = 0
        return d_inputs

class Activation_Softmax:
    def forward(self, i):
        self.exp_values = np.exp(i - np.max(i, axis=1, keepdims=True))
        self.norm_values = self.exp_values / np.sum(self.exp_values, axis=1, keepdims=True)
        self.output = self.norm_values.copy()
        return self.norm_values
    def backward(self, d_values):
        self.d_inputs = np.empty_like(d_values)

        for index, (single_output, single_dvalues) in enumerate(
            zip(self.output, d_values)
        ):
            single_output = single_output.reshape(-1, 1)

            jacobian = (
                np.diagflat(single_output)
                - single_output @ single_output.T
            )

            self.d_inputs[index] = single_dvalues @ jacobian

        return self.d_inputs

class Loss:
    def calculate(self, pred, target):
        sample_losses = self.forward(pred, target)
        return np.mean(sample_losses)
    def backward(self, pred, target):
        sample_losses = self.backward(pred, target)
        return sample_losses

class Loss_CategoricalCrossEntropy(Loss):
    def forward(self, pred, target):
        pred_clipped = np.clip(pred, 1e-7, 1-1e-7)
        sample_losses = -np.sum(target*np.log(pred_clipped), axis=1)

        return sample_losses
    def backward(self, pred, target):
        samples = len(pred)

        pred = np.clip(pred, 1e-7, 1 - 1e-7)

        d_inputs = -target / pred
        d_inputs /= samples

        return d_inputs
