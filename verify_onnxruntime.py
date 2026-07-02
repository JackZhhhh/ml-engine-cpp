import onnxruntime as rt
import numpy as np
from PIL import Image

# Load the same image your C++ engine used
img = np.array(Image.open("models/digit.png").convert("L"), dtype=np.float32)
img = img / 255.0
img = img.flatten().reshape(1, 784)

# Run through ONNX Runtime
sess = rt.InferenceSession("models/mnist_mlp.onnx")
input_name = sess.get_inputs()[0].name
output_name = sess.get_outputs()[0].name

raw_output = sess.run([output_name], {input_name: img})[0]

# Softmax
e = np.exp(raw_output - raw_output.max())
probs = e / e.sum()

print("raw output:", raw_output)
print("probabilities:", probs)
print("predicted digit:", np.argmax(probs))