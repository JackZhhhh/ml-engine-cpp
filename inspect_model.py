import onnx
model = onnx.load("models/mnist_mlp.onnx")
print("Number of nodes:", len(model.graph.node))
for node in model.graph.node:
    print(f"  op_type: {node.op_type}, inputs: {list(node.input)}, outputs: {list(node.output)}")