import torch
import torch.nn as nn

# A tiny 2-layer MLP — same architecture as your hardcoded C++ network!
class TinyMNIST(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 32)   # 784 = 28x28 flattened pixels
        self.fc2 = nn.Linear(32, 10)    # 10 = digits 0-9

    def forward(self, x):
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.fc2(x)
        return x  # raw scores (softmax applied separately)

model = TinyMNIST()

# We're NOT actually training on real data right now — just initializing
# random weights so we have *something* to export. Good enough to prove
# your engine can load and run a real ONNX file correctly.
model.eval()

# Export to ONNX
dummy_input = torch.randn(1, 784)  # one fake input: batch of 1, 784 pixels
torch.onnx.export(
    model,
    dummy_input,
    "models/mnist_mlp.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=12
)

print("Exported models/mnist_mlp.onnx")

# Save the same random weights so we can verify with numpy later
torch.save(model.state_dict(), "models/mnist_weights.pt")
print("Also saved raw weights to models/mnist_weights.pt for verification")