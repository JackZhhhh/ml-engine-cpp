import numpy as np

W1 = np.array([[ 0.1,  0.2, -0.1,  0.4],
               [-0.3,  0.2, -0.2,  0.1],
               [ 0.5,  0.3,  0.0, -0.4]], dtype=np.float32)
b1 = np.array([0.1, -0.1, 0.2], dtype=np.float32)

W2 = np.array([[ 0.5, -0.2,  0.1],
               [-0.3,  0.4,  0.2]], dtype=np.float32)
b2 = np.array([0.0, 0.1], dtype=np.float32)

x = np.array([[1.0, 0.5, -0.5, 2.0]], dtype=np.float32)

h1     = x @ W1.T + b1
h1_act = np.maximum(0, h1)
h2     = h1_act @ W2.T + b2
e      = np.exp(h2 - h2.max())
out    = e / e.sum()

print("after layer 1:", h1)
print("after relu:   ", h1_act)
print("after layer 2:", h2)
print("final output: ", out)
print("predicted:    ", np.argmax(out))