#pragma once

#include <vector>

// Follows the motion of the live video and moves AI frames along with it, so the
// output keeps reacting while the model works on the next frame.
//
// Optical flow is measured between consecutive live frames at low resolution and
// added up since each AI frame's source was captured.
class LiveMotion {
public:
    static constexpr int kInputWidth = 320;
    static constexpr int kInputHeight = 192;

    enum class Frame { Previous, Current };

    // Forgets all motion. Call when the video source changes.
    void reset();
    // Tightly packed RGB, kInputWidth x kInputHeight, top row first.
    void track(const unsigned char * rgb);
    // The newest tracked frame was sent to the model.
    void sourceCaptured();
    // The model finished the frame sent last; it becomes the current AI frame.
    void resultReceived();
    // Moves an RGB image by the motion since its source was captured. An amount
    // of 0 leaves it in place and 1 follows the video fully.
    void warp(Frame frame, const unsigned char * source, unsigned char * result,
              int width, int height, float amount) const;

private:
    // Offsets, in flow pixels, from a live position to its place in the AI frame.
    struct Field {
        std::vector<float> x, y;
    };

    static constexpr int kLevels = 4;
    static constexpr int kWidth = kInputWidth / 2;
    static constexpr int kHeight = kInputHeight / 2;

    void measureFlow();
    void advance(Field & field) const;
    static void clear(Field & field);

    std::vector<float> live[kLevels];
    std::vector<float> last[kLevels];
    bool hasLast = false;
    Field flow;
    Field previous, current, pending;
};
