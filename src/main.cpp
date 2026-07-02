#include "tensor.h"
#include "linear.h"
#include "activations.h"
#include <iostream>

int main() {
    std::cout << "=== 2-Layer MLP ===\n\n";

    // Layer 1: 4 inputs → 3 hidden neurons
    Linear layer1(
        Tensor({ 0.1f,  0.2f, -0.1f,  0.4f,   // W shape: (3 x 4)
                -0.3f,  0.2f, -0.2f,  0.1f,
                 0.5f,  0.3f,  0.0f, -0.4f}, {3, 4}),
        Tensor({0.1f, -0.1f, 0.2f}, {3})       // b shape: (3)
    );

    // Layer 2: 3 hidden neurons → 2 output classes
    Linear layer2(
        Tensor({ 0.5f, -0.2f,  0.1f,           // W shape: (2 x 3)
                -0.3f,  0.4f,  0.2f}, {2, 3}),
        Tensor({0.0f, 0.1f}, {2})               // b shape: (2)
    );

    // Input: 1 sample with 4 features
    Tensor x({1.0f, 0.5f, -0.5f, 2.0f}, {1, 4});
    x.print("input");

    // Forward pass
    Tensor h1 = layer1.forward(x);
    h1.print("after layer 1");

    Tensor h1_act = relu(h1);
    h1_act.print("after relu");

    Tensor h2 = layer2.forward(h1_act);
    h2.print("after layer 2");

    Tensor out = softmax(h2);
    out.print("final output");

    // Predicted class (whichever probability is higher)
    int pred = (out(0,0) > out(0,1)) ? 0 : 1;
    std::cout << "\nPredicted class: " << pred << "\n";

    return 0;
}