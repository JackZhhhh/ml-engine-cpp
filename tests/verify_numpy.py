"""
verify_numpy.py — verify your C++ engine against numpy

Run this after main.cpp to confirm your math is correct.
The weights here exactly match the hardcoded values in main.cpp.

Usage:
    python3 tests/verify_numpy.py
"""

import numpy as np

# Exact same weights as main.cpp
W1 = np.array([
    [ 0.1,  0.2, -0.1],
    [ 0.4, -0.3,  0.2],
    [-0.2,  0.1,  0.5],
    [ 0.3,  0.0, -0.4],
], dtype=np.float32)

b1 = np.array([0.1, -0.1, 0.2], dtype=np.float32)

W2 = np.array([
    [ 0.5, -0.3],
    [-0.2,  0.4],
    [ 0.1,  0.2],
], dtype=np.float32)

b2 = np.array([0.0, 0.1], dtype=np.float32)

x = np.array([[1.0, 0.5, -0.5, 2.0]], dtype=np.float32)  # shape (1, 4)

# Forward pass (same as main.cpp)
h1 = x @ W1 + b1
h1_relu = np.maximum(0, h1)
h2 = h1_relu @ W2 + b2

# Softmax
e = np.exp(h2 - h2.max(axis=1, keepdims=True))
out = e / e.sum(axis=1, keepdims=True)

print("=== numpy reference values ===")
print(f"After layer 1 (linear):  {h1}")
print(f"After ReLU:              {h1_relu}")
print(f"After layer 2 (linear):  {h2}")
print(f"Final output (softmax):  {out}")
print(f"Probability sum:         {out.sum():.6f}")
print(f"Predicted class:         {np.argmax(out)}")
print()
print("Compare these values to your C++ output.")
print("They should match to at least 4 decimal places.")
