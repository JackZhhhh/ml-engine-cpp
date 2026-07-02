import onnx
import numpy as np
from onnx import numpy_helper

model = onnx.load("models/mnist_mlp.onnx")

weights = {}
for init in model.graph.initializer:
    weights[init.name] = numpy_helper.to_array(init)

# Same fake input as C++: 784 values, all 0.5
x = np.full((1, 784), 0.5, dtype=np.float32)

# Layer 1: Gemm (fc1.weight is [32, 784], so we transpose)
h1 = x @ weights["fc1.weight"].T + weights["fc1.bias"]
h1_relu = np.maximum(0, h1)

# Layer 2: Gemm (fc2.weight is [10, 32], so we transpose)
h2 = h1_relu @ weights["fc2.weight"].T + weights["fc2.bias"]

# Softmax
e = np.exp(h2 - h2.max())
probs = e / e.sum()

print("raw output:", h2)
print("probabilities:", probs)
print("predicted digit:", np.argmax(probs), f"({probs.max()*100:.4f}% confidence)")