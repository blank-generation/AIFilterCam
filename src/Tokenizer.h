#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

// Turns a prompt into the token numbers SD-Turbo's text encoder reads, using
// byte pair encoding with the model's own vocabulary.
//
// Matches Apple's ml-stable-diffusion, which splits words only at spaces.
class Tokenizer {
public:
    // Reads vocab.json and merges.txt from the model folder.
    bool load(const std::string & folder);
    // Always returns `length` tokens: padded, or cut off if the prompt is longer.
    std::vector<int32_t> encode(const std::string & text, size_t length) const;

private:
    std::vector<std::string> splitWord(std::vector<std::string> parts) const;
    int32_t idFor(const std::string & token) const;

    std::unordered_map<std::string, int32_t> vocabulary;
    // Pairs that can be joined, as "first second", and their priority.
    std::unordered_map<std::string, int> merges;
};
