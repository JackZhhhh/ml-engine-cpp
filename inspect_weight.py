import onnx

model = onnx.load("models/mnist_mlp.onnx")

for init in model.graph.initializer:
    if init.name == "fc2.weight":
        print("name:", init.name)
        print("dims:", list(init.dims))
        print("data_type:", init.data_type)
        print("raw_data length:", len(init.raw_data))
        print("float_data length:", len(init.float_data))
        print("int32_data length:", len(init.int32_data))
        print("int64_data length:", len(init.int64_data))
        print("double_data length:", len(init.double_data))
        print("has external_data:", len(init.external_data) > 0)
        print("data_location:", init.data_location)