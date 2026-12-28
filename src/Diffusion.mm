#include "Diffusion.h"
#include "Tokenizer.h"

#import <CoreML/CoreML.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

namespace {
constexpr int kPixels = Diffusion::kWidth * Diffusion::kHeight;
constexpr int kLatentSize = 4 * (Diffusion::kWidth / 8) * (Diffusion::kHeight / 8);
// The text encoder's output: this many tokens, with this many values each.
constexpr int kPromptTokens = 77;
constexpr int kPromptChannels = 1024;
constexpr int kTrainingSteps = 1000;
// Scale between the image encoder's output and what the denoiser works on.
constexpr float kLatentScale = 0.18215f;

MLModel * loadModel(const std::string & folder, const char * name) {
    MLModelConfiguration * configuration = [[MLModelConfiguration alloc] init];
    configuration.computeUnits = MLComputeUnitsCPUAndGPU;
    NSURL * url = [NSURL fileURLWithPath:@((folder + "/" + name + ".mlmodelc").c_str())];
    NSError * error = nil;
    MLModel * model = [MLModel modelWithContentsOfURL:url
                                        configuration:configuration
                                                error:&error];
    if (model == nil) {
        NSLog(@"Could not load %s: %@", name, error);
    }
    return model;
}

// An array of the shape and type the model asks for, reused for every frame.
MLMultiArray * inputArray(MLModel * model, NSString * name, NSInteger count) {
    MLMultiArrayConstraint * constraint =
        model.modelDescription.inputDescriptionsByName[name].multiArrayConstraint;
    const bool supported = constraint.dataType == MLMultiArrayDataTypeFloat16 ||
                           constraint.dataType == MLMultiArrayDataTypeFloat32;
    if (constraint == nil || !supported) {
        return nil;
    }
    MLMultiArray * array = [[MLMultiArray alloc] initWithShape:constraint.shape
                                                      dataType:constraint.dataType
                                                         error:nil];
    return array.count == count ? array : nil;
}

void write(MLMultiArray * array, const float * values, size_t count, size_t offset = 0) {
    [array getMutableBytesWithHandler:^(void * bytes, NSInteger, NSArray<NSNumber *> *) {
        if (array.dataType == MLMultiArrayDataTypeFloat16) {
            std::copy(values, values + count, static_cast<_Float16 *>(bytes) + offset);
        } else {
            std::copy(values, values + count, static_cast<float *>(bytes) + offset);
        }
    }];
}

template <typename Value>
void copyRows(const Value * source, MLMultiArray * array, float * result, size_t count) {
    // Core ML may leave gaps between rows, so follow its strides.
    const int last = static_cast<int>(array.shape.count) - 1;
    const size_t rowLength = array.shape[last].unsignedLongValue;
    const size_t rowStride = array.strides[last].unsignedLongValue;
    std::vector<size_t> position(last, 0);
    for (size_t written = 0; written + rowLength <= count; written += rowLength) {
        const Value * row = source;
        for (int axis = 0; axis < last; ++axis) {
            row += position[axis] * array.strides[axis].unsignedLongValue;
        }
        if (rowStride == 1) {
            std::copy(row, row + rowLength, result + written);
        } else {
            for (size_t i = 0; i < rowLength; ++i) {
                result[written + i] = row[i * rowStride];
            }
        }
        for (int axis = last - 1; axis >= 0; --axis) {
            if (++position[axis] < array.shape[axis].unsignedLongValue) {
                break;
            }
            position[axis] = 0;
        }
    }
}

// Reads the first `count` values.
bool read(MLMultiArray * array, float * result, size_t count) {
    if (array == nil || static_cast<size_t>(array.count) < count) {
        return false;
    }
    __block bool supported = true;
    [array getBytesWithHandler:^(const void * bytes, NSInteger) {
        if (array.dataType == MLMultiArrayDataTypeFloat16) {
            copyRows(static_cast<const _Float16 *>(bytes), array, result, count);
        } else if (array.dataType == MLMultiArrayDataTypeFloat32) {
            copyRows(static_cast<const float *>(bytes), array, result, count);
        } else {
            supported = false;
        }
    }];
    return supported;
}
}

struct Diffusion::Models {
    Tokenizer tokenizer;
    MLModel * textEncoder;
    MLModel * imageEncoder;
    MLModel * denoiser;
    MLModel * imageDecoder;

    NSString * tokensName;
    MLMultiArray * tokens;
    MLMultiArray * image;
    MLMultiArray * sample;
    MLMultiArray * timestep;
    MLMultiArray * prompt;
    MLMultiArray * latent;

    // Runs a model and copies out the start of one of its outputs.
    static bool run(MLModel * model, NSDictionary * inputs, NSString * output,
                    float * result, size_t count) {
        NSError * error = nil;
        MLDictionaryFeatureProvider * features =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:inputs error:&error];
        id<MLFeatureProvider> outputs = features == nil ? nil :
            [model predictionFromFeatures:features error:&error];
        if (outputs == nil) {
            NSLog(@"Core ML failed to make %@: %@", output, error);
            return false;
        }
        return read([outputs featureValueForName:output].multiArrayValue, result, count);
    }
};

Diffusion::Diffusion() = default;
Diffusion::~Diffusion() = default;

bool Diffusion::load(const std::string & folder) {
    modelFolder = folder;
    models = nullptr;
    @autoreleasepool {
        auto loading = std::make_unique<Models>();
        if (!loading->tokenizer.load(folder)) {
            NSLog(@"Could not read vocab.json and merges.txt");
            return false;
        }
        loading->textEncoder = loadModel(folder, "TextEncoder");
        loading->imageEncoder = loadModel(folder, "VAEEncoder");
        loading->denoiser = loadModel(folder, "Unet");
        loading->imageDecoder = loadModel(folder, "VAEDecoder");
        if (loading->textEncoder == nil || loading->imageEncoder == nil ||
            loading->denoiser == nil || loading->imageDecoder == nil) {
            return false;
        }

        loading->tokensName =
            loading->textEncoder.modelDescription.inputDescriptionsByName.allKeys.firstObject;
        loading->tokens = inputArray(loading->textEncoder, loading->tokensName, kPromptTokens);
        loading->image = inputArray(loading->imageEncoder, @"x", kPixels * 3);
        // The denoiser takes everything in pairs, for a guidance feature that
        // SD-Turbo doesn't use. Both halves get the same values.
        loading->sample = inputArray(loading->denoiser, @"sample", kLatentSize * 2);
        loading->timestep = inputArray(loading->denoiser, @"timestep", 2);
        loading->prompt = inputArray(loading->denoiser, @"encoder_hidden_states",
                                     kPromptTokens * kPromptChannels * 2);
        loading->latent = inputArray(loading->imageDecoder, @"z", kLatentSize);
        if (loading->tokens == nil || loading->image == nil || loading->sample == nil ||
            loading->timestep == nil || loading->prompt == nil || loading->latent == nil) {
            NSLog(@"The models do not have the inputs AIFilterCam expects");
            return false;
        }
        models = std::move(loading);
    }

    // How much of the image is left at each noise level SD-Turbo was trained on.
    signalLevels.resize(kTrainingSteps);
    const double first = std::sqrt(0.00085);
    const double last = std::sqrt(0.012);
    double level = 1.0;
    for (int i = 0; i < kTrainingSteps; ++i) {
        const double beta = first + (last - first) * i / (kTrainingSteps - 1);
        level *= 1.0 - beta * beta;
        signalLevels[i] = static_cast<float>(level);
    }

    image.resize(kPixels * 3);
    latent.resize(kLatentSize);
    noisy.resize(kLatentSize);
    predicted.resize(kLatentSize);
    hasPrompt = false;
    noiseSeed = -1;
    return true;
}

bool Diffusion::encodePrompt(const std::string & prompt) {
    if (hasPrompt && prompt == encodedPrompt) {
        return true;
    }
    hasPrompt = false;

    const std::vector<int32_t> ids = models->tokenizer.encode(prompt, kPromptTokens);
    const std::vector<float> tokens(ids.begin(), ids.end());
    write(models->tokens, tokens.data(), tokens.size());
    std::vector<float> encoded(kPromptTokens * kPromptChannels);
    if (!Models::run(models->textEncoder, @{models->tokensName: models->tokens},
                     @"last_hidden_state", encoded.data(), encoded.size())) {
        return false;
    }

    // The text encoder groups values by token and the denoiser by channel.
    std::vector<float> arranged(encoded.size());
    for (int token = 0; token < kPromptTokens; ++token) {
        for (int channel = 0; channel < kPromptChannels; ++channel) {
            arranged[channel * kPromptTokens + token] =
                encoded[token * kPromptChannels + channel];
        }
    }
    write(models->prompt, arranged.data(), arranged.size());
    write(models->prompt, arranged.data(), arranged.size(), arranged.size());
    encodedPrompt = prompt;
    hasPrompt = true;
    return true;
}

void Diffusion::makeNoise(int seed) {
    if (seed == noiseSeed && !noise.empty()) {
        return;
    }
    // The same sequence as NumPy's RandomState(seed).randn(), which Apple's
    // pipeline uses too, so a seed gives the same picture in both.
    std::mt19937 random(static_cast<uint32_t>(seed));
    const auto uniform = [&random] {
        const double high = random() >> 5;
        const double low = random() >> 6;
        return (high * 67108864.0 + low) / 9007199254740992.0;
    };
    noise.resize(kLatentSize);
    for (int i = 0; i < kLatentSize; i += 2) {
        double x, y, squared;
        do {
            x = 2.0 * uniform() - 1.0;
            y = 2.0 * uniform() - 1.0;
            squared = x * x + y * y;
        } while (squared >= 1.0 || squared == 0.0);
        const double scale = std::sqrt(-2.0 * std::log(squared) / squared);
        noise[i] = static_cast<float>(scale * y);
        noise[i + 1] = static_cast<float>(scale * x);
    }
    noiseSeed = seed;
}

bool Diffusion::generate(const unsigned char * source, const Settings & settings,
                         std::vector<unsigned char> & result) {
    if (models == nullptr && (modelFolder.empty() || !load(modelFolder))) {
        return false;
    }
    // Very rarely, Core ML throws just after the models load. Left alone, that
    // would end the app, so start again with fresh models on the next frame.
    @try {
        return repaint(source, settings, result);
    } @catch (NSException * exception) {
        NSLog(@"Core ML stopped, reloading the models: %@", exception);
        models = nullptr;
        return false;
    }
}

bool Diffusion::repaint(const unsigned char * source, const Settings & settings,
                        std::vector<unsigned char> & result) {
    @autoreleasepool {
        if (!encodePrompt(settings.prompt)) {
            return false;
        }
        makeNoise(settings.seed);

        for (int channel = 0; channel < 3; ++channel) {
            float * plane = image.data() + channel * kPixels;
            for (int i = 0; i < kPixels; ++i) {
                plane[i] = source[i * 3 + channel] / 127.5f - 1.0f;
            }
        }
        write(models->image, image.data(), image.size());
        if (!Models::run(models->imageEncoder, @{@"x": models->image}, @"latent",
                         latent.data(), latent.size())) {
            return false;
        }
        for (float & value : latent) {
            value *= kLatentScale;
        }

        // Each pass adds noise, less every time, and has the model remove it.
        const int steps = std::max(settings.steps, 1);
        const float strength = std::clamp(settings.strength, 0.0f, 1.0f);
        for (int step = 0; step < steps; ++step) {
            const float amount = strength * (steps - step) / steps;
            const int timestep = std::clamp(
                static_cast<int>(std::lround(amount * kTrainingSteps)) - 1,
                0, kTrainingSteps - 1);
            const float signal = std::sqrt(signalLevels[timestep]);
            const float spread = std::sqrt(1.0f - signalLevels[timestep]);
            for (int i = 0; i < kLatentSize; ++i) {
                noisy[i] = signal * latent[i] + spread * noise[i];
            }

            const float timesteps[2] = {static_cast<float>(timestep),
                                        static_cast<float>(timestep)};
            write(models->timestep, timesteps, 2);
            write(models->sample, noisy.data(), noisy.size());
            write(models->sample, noisy.data(), noisy.size(), noisy.size());
            NSDictionary * inputs = @{@"sample": models->sample,
                                      @"timestep": models->timestep,
                                      @"encoder_hidden_states": models->prompt};
            if (!Models::run(models->denoiser, inputs, @"noise_pred",
                             predicted.data(), predicted.size())) {
                return false;
            }
            for (int i = 0; i < kLatentSize; ++i) {
                latent[i] = (noisy[i] - spread * predicted[i]) / signal;
            }
        }

        for (float & value : latent) {
            value /= kLatentScale;
        }
        write(models->latent, latent.data(), latent.size());
        if (!Models::run(models->imageDecoder, @{@"z": models->latent}, @"image",
                         image.data(), image.size())) {
            return false;
        }
        result.resize(kPixels * 3);
        for (int channel = 0; channel < 3; ++channel) {
            const float * plane = image.data() + channel * kPixels;
            for (int i = 0; i < kPixels; ++i) {
                result[i * 3 + channel] = static_cast<unsigned char>(
                    std::clamp((plane[i] + 1.0f) * 127.5f, 0.0f, 255.0f) + 0.5f);
            }
        }
    }
    return true;
}
