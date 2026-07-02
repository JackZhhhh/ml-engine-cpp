import onnx

# Load the model, making sure to actually pull in the external data
# that's currently scattered in a separate companion file
m = onnx.load("models/mnist_mlp.onnx", load_external_data=True)

# Save it back out with everything embedded inline (no external files)
onnx.save(m, "models/mnist_mlp.onnx", save_as_external_data=False)

print("Re-saved with all data embedded inline")