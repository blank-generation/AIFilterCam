#pragma once

#include <memory>
#include <string>
#include <vector>

// Repaints an image from a text prompt with SD-Turbo, running on Core ML.
//
// The prompt and the noise are only worked out again when they change, so each
// frame costs little more than the models themselves. Use from one thread.
class Diffusion {
public:
    static constexpr int kWidth = 640;
    static constexpr int kHeight = 384;

    struct Settings {
        std::string prompt;
        // How much noise the image starts from: near 0 keeps it, 1 replaces it.
        float strength = 0.5f;
        // Denoiser passes. More add detail and take longer.
        int steps = 1;
        int seed = 42;
    };

    Diffusion();
    ~Diffusion();

    // The folder holds the four compiled models, vocab.json and merges.txt.
    bool load(const std::string & folder);
    // Images are tightly packed RGB, kWidth x kHeight, top row first. After a
    // failure, call again to retry.
    bool generate(const unsigned char * image, const Settings & settings,
                  std::vector<unsigned char> & result);

private:
    struct Models;

    bool repaint(const unsigned char * image, const Settings & settings,
                 std::vector<unsigned char> & result);
    bool encodePrompt(const std::string & prompt);
    void makeNoise(int seed);

    std::string modelFolder;
    std::unique_ptr<Models> models;
    std::vector<float> signalLevels;
    std::vector<float> noise;
    std::vector<float> image, latent, noisy, predicted;
    std::string encodedPrompt;
    bool hasPrompt = false;
    int noiseSeed = -1;
};
