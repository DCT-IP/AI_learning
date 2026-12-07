import numpy as np

def linear(x):
    return x

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def relu(x):
    return np.maximum(0, x)

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def softmax(x):
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(
        exp_values,
        axis=-1,
        keepdims=True
    )