#include "../generated/onnx.pb.h"
#include "../include/weight_loader.h"
#include "../include/executor.h"
#include "../include/activations.h"
#include <iostream>
#include <fstream>
#include <chrono>

// stb_image: single header image loader
// The #define tells it to include the implementation (not just declarations)
// Only do this in ONE .cpp file across your whole project
#define STB_IMAGE_IMPLEMENTATION
#include "../include/stb_image.h"

// ============================================================
//  run_inference.cpp — Day 4
//
//  Loads a real PNG image, preprocesses it, runs it through
//  your engine, times it, and prints the prediction.
// ============================================================

// Load a 28x28 grayscale PNG and return a (1, 784) Tensor
// with pixel values normalized from [0, 255] to [0.0, 1.0]
Tensor load_image(const std::string& path) {
    int width, height, channels;

    // stbi_load reads the PNG and returns raw pixel bytes
    // The last arg (1) forces grayscale output regardless of source format
    unsigned char* pixels = stbi_load(path.c_str(), &width, &height, &channels, 1);

    if (!pixels) {
        throw std::runtime_error("Failed to load image: " + path);
    }

    std::cout << "Loaded image: " << width << "x" << height
              << " (" << channels << " channels before grayscale)\n";

    if (width != 28 || height != 28) {
        stbi_image_free(pixels);
        throw std::runtime_error("Expected 28x28 image, got "
            + std::to_string(width) + "x" + std::to_string(height));
    }

    // Normalize to [0, 1] and flatten to a 784-element vector
    std::vector<float> values(784);
    for (int i = 0; i < 784; i++) {
        values[i] = pixels[i] / 255.0f;
    }

    stbi_image_free(pixels); // stb_image allocates memory, we must free it
    return Tensor(values, {1, 784});
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <model.onnx> <image.png>\n";
        return 1;
    }

    // --- Load model ---
    std::ifstream file(argv[1], std::ios::binary);
    std::string file_contents((std::istreambuf_iterator<char>(file)),
                                std::istreambuf_iterator<char>());
    onnx::ModelProto model;
    if (!model.ParseFromString(file_contents)) {
        std::cerr << "Failed to parse model\n";
        return 1;
    }

    const onnx::GraphProto& graph = model.graph();
    auto weights = build_weight_map(graph);
    std::cout << "Loaded model with " << weights.size() << " weight tensors.\n";

    // --- Load and preprocess image ---
    Tensor input = load_image(argv[2]);
    std::cout << "Input tensor: ";
    input.print();

    // --- Run inference (single pass) ---
    auto t0 = std::chrono::high_resolution_clock::now();
    Tensor raw_output = run_graph(graph, weights, input, true);
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "\nSingle inference: " << ms << " ms\n";

    // --- Softmax + prediction ---
    Tensor probs = softmax(raw_output);
    probs.print("probabilities");

    int pred = 0;
    float max_val = probs(0, 0);
    for (int i = 1; i < probs.cols(); i++) {
        if (probs(0, i) > max_val) {
            max_val = probs(0, i);
            pred = i;
        }
    }
    std::cout << "\nPredicted digit: " << pred
              << " (" << max_val * 100.0f << "% confidence)\n";

    // --- Average over 100 runs for stable timing ---
    std::cout << "\nRunning 100 inferences for average timing...\n";
    auto t2 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 100; i++) {
        run_graph(graph, weights, input);
    }
    auto t3 = std::chrono::high_resolution_clock::now();

    double avg_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / 100.0;
    std::cout << "Average inference time (100 runs): " << avg_ms << " ms\n";
    std::cout << "\n*** BASELINE TIME TO BEAT: " << avg_ms << " ms ***\n";
    std::cout << "Write this down — Day 5 tiling should beat it.\n";

    return 0;
}