import onnx

model = onnx.load("models/mnist_mlp.onnx", load_external_data=True)

for init in model.graph.initializer:
    if init.name == "fc2.weight":
        print("name:", init.name)
        print("raw_data type:", type(init.raw_data))
        print("raw_data first 20 bytes:", init.raw_data[:20])
        print("raw_data total bytes:", len(init.raw_data))

        # Also check: is this a Lazy/External tensor under the hood?
        print("HasField raw_data:", init.HasField("raw_data"))
        print("WhichOneof data_location:", init.data_location)

        # Try the actual numpy helper that ONNX provides
        from onnx import numpy_helper
        arr = numpy_helper.to_array(init)
        print("numpy_helper shape:", arr.shape)
        print("numpy_helper first values:", arr.flatten()[:5])