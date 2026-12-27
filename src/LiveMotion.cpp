#include "LiveMotion.h"

#include <algorithm>
#include <cmath>

namespace {
constexpr int kIterations = 3;
constexpr int kWindowRadius = 3;
// Holds textureless areas still instead of letting camera noise move them.
constexpr float kDamping = 12.0f;

float sample(const std::vector<float> & image, int width, int height, float x, float y) {
    x = std::clamp(x, 0.0f, width - 1.001f);
    y = std::clamp(y, 0.0f, height - 1.001f);
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const float mixX = x - x0;
    const float mixY = y - y0;
    const float * row = image.data() + static_cast<size_t>(y0) * width + x0;
    const float top = row[0] + (row[1] - row[0]) * mixX;
    const float bottom = row[width] + (row[width + 1] - row[width]) * mixX;
    return top + (bottom - top) * mixY;
}

// Box blur with a running sum, clamping at the edges.
void blur(std::vector<float> & image, int width, int height, int radius,
          std::vector<float> & scratch) {
    scratch.resize(image.size());
    const float scale = 1.0f / (2 * radius + 1);
    for (int y = 0; y < height; ++y) {
        const float * in = image.data() + static_cast<size_t>(y) * width;
        float * out = scratch.data() + static_cast<size_t>(y) * width;
        float sum = 0.0f;
        for (int k = -radius; k <= radius; ++k) {
            sum += in[std::clamp(k, 0, width - 1)];
        }
        for (int x = 0; x < width; ++x) {
            out[x] = sum * scale;
            sum += in[std::min(x + radius + 1, width - 1)] - in[std::max(x - radius, 0)];
        }
    }
    std::vector<float> sums(width, 0.0f);
    for (int k = -radius; k <= radius; ++k) {
        const float * in = scratch.data() + static_cast<size_t>(std::clamp(k, 0, height - 1)) * width;
        for (int x = 0; x < width; ++x) {
            sums[x] += in[x];
        }
    }
    for (int y = 0; y < height; ++y) {
        float * out = image.data() + static_cast<size_t>(y) * width;
        const float * enter = scratch.data() + static_cast<size_t>(std::min(y + radius + 1, height - 1)) * width;
        const float * leave = scratch.data() + static_cast<size_t>(std::max(y - radius, 0)) * width;
        for (int x = 0; x < width; ++x) {
            out[x] = sums[x] * scale;
            sums[x] += enter[x] - leave[x];
        }
    }
}

std::vector<float> halve(const std::vector<float> & image, int width, int height) {
    const int halfWidth = width / 2;
    const int halfHeight = height / 2;
    std::vector<float> result(static_cast<size_t>(halfWidth) * halfHeight);
    for (int y = 0; y < halfHeight; ++y) {
        const float * a = image.data() + static_cast<size_t>(y) * 2 * width;
        const float * b = a + width;
        for (int x = 0; x < halfWidth; ++x) {
            result[static_cast<size_t>(y) * halfWidth + x] =
                (a[x * 2] + a[x * 2 + 1] + b[x * 2] + b[x * 2 + 1]) * 0.25f;
        }
    }
    return result;
}
}

void LiveMotion::clear(Field & field) {
    field.x.assign(static_cast<size_t>(kWidth) * kHeight, 0.0f);
    field.y.assign(static_cast<size_t>(kWidth) * kHeight, 0.0f);
}

void LiveMotion::reset() {
    hasLast = false;
    clear(previous);
    clear(current);
    clear(pending);
}

void LiveMotion::sourceCaptured() {
    clear(pending);
}

void LiveMotion::resultReceived() {
    previous = std::move(current);
    current = pending;
}

void LiveMotion::track(const unsigned char * rgb) {
    if (current.x.empty()) {
        reset();
    }

    std::vector<float> gray(static_cast<size_t>(kInputWidth) * kInputHeight);
    for (size_t i = 0; i < gray.size(); ++i) {
        gray[i] = rgb[i * 3] * 0.299f + rgb[i * 3 + 1] * 0.587f + rgb[i * 3 + 2] * 0.114f;
    }
    live[0] = halve(gray, kInputWidth, kInputHeight);
    std::vector<float> scratch;
    blur(live[0], kWidth, kHeight, 1, scratch);
    for (int level = 1; level < kLevels; ++level) {
        live[level] = halve(live[level - 1], kWidth >> (level - 1), kHeight >> (level - 1));
    }

    if (hasLast) {
        measureFlow();
        advance(previous);
        advance(current);
        advance(pending);
    }
    std::swap(live, last);
    hasLast = true;
}

// Coarse-to-fine Lucas-Kanade. Finds where each live pixel was in the last frame.
void LiveMotion::measureFlow() {
    std::vector<float> xx, xy, yy, xt, yt, scratch;
    for (int level = kLevels - 1; level >= 0; --level) {
        const int width = kWidth >> level;
        const int height = kHeight >> level;
        const size_t size = static_cast<size_t>(width) * height;

        if (level == kLevels - 1) {
            flow.x.assign(size, 0.0f);
            flow.y.assign(size, 0.0f);
        } else {
            Field finer;
            finer.x.resize(size);
            finer.y.resize(size);
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    const size_t i = static_cast<size_t>(y) * width + x;
                    const float coarseX = (x + 0.5f) * 0.5f - 0.5f;
                    const float coarseY = (y + 0.5f) * 0.5f - 0.5f;
                    finer.x[i] = 2.0f * sample(flow.x, width / 2, height / 2, coarseX, coarseY);
                    finer.y[i] = 2.0f * sample(flow.y, width / 2, height / 2, coarseX, coarseY);
                }
            }
            flow = std::move(finer);
        }

        const std::vector<float> & now = live[level];
        const std::vector<float> & before = last[level];
        std::vector<float> gradientX(size), gradientY(size);
        for (int y = 0; y < height; ++y) {
            const int up = std::max(y - 1, 0) * width;
            const int down = std::min(y + 1, height - 1) * width;
            for (int x = 0; x < width; ++x) {
                const size_t i = static_cast<size_t>(y) * width + x;
                gradientX[i] = (now[y * width + std::min(x + 1, width - 1)] -
                                now[y * width + std::max(x - 1, 0)]) * 0.5f;
                gradientY[i] = (now[down + x] - now[up + x]) * 0.5f;
            }
        }
        xx.resize(size);
        xy.resize(size);
        yy.resize(size);
        for (size_t i = 0; i < size; ++i) {
            xx[i] = gradientX[i] * gradientX[i];
            xy[i] = gradientX[i] * gradientY[i];
            yy[i] = gradientY[i] * gradientY[i];
        }
        blur(xx, width, height, kWindowRadius, scratch);
        blur(xy, width, height, kWindowRadius, scratch);
        blur(yy, width, height, kWindowRadius, scratch);

        for (int iteration = 0; iteration < kIterations; ++iteration) {
            xt.resize(size);
            yt.resize(size);
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    const size_t i = static_cast<size_t>(y) * width + x;
                    const float difference = now[i] -
                        sample(before, width, height, x + flow.x[i], y + flow.y[i]);
                    xt[i] = gradientX[i] * difference;
                    yt[i] = gradientY[i] * difference;
                }
            }
            blur(xt, width, height, kWindowRadius, scratch);
            blur(yt, width, height, kWindowRadius, scratch);
            for (size_t i = 0; i < size; ++i) {
                const float a = xx[i] + kDamping;
                const float d = yy[i] + kDamping;
                const float scale = 1.0f / (a * d - xy[i] * xy[i]);
                flow.x[i] += std::clamp((d * xt[i] - xy[i] * yt[i]) * scale, -2.0f, 2.0f);
                flow.y[i] += std::clamp((a * yt[i] - xy[i] * xt[i]) * scale, -2.0f, 2.0f);
            }
            blur(flow.x, width, height, 1, scratch);
            blur(flow.y, width, height, 1, scratch);
        }
    }

    // On a cut there is nothing to follow; ignore flow that doesn't explain the change.
    float still = 0.0f;
    float moved = 0.0f;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const size_t i = static_cast<size_t>(y) * kWidth + x;
            still += std::abs(live[0][i] - last[0][i]);
            moved += std::abs(live[0][i] - sample(last[0], kWidth, kHeight,
                                                  x + flow.x[i], y + flow.y[i]));
        }
    }
    const float pixels = static_cast<float>(kWidth * kHeight);
    if (moved / pixels > 25.0f || moved > still) {
        clear(flow);
    }
}

void LiveMotion::advance(Field & field) const {
    Field next;
    next.x.resize(field.x.size());
    next.y.resize(field.y.size());
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const size_t i = static_cast<size_t>(y) * kWidth + x;
            const float fromX = x + flow.x[i];
            const float fromY = y + flow.y[i];
            next.x[i] = flow.x[i] + sample(field.x, kWidth, kHeight, fromX, fromY);
            next.y[i] = flow.y[i] + sample(field.y, kWidth, kHeight, fromX, fromY);
        }
    }
    field = std::move(next);
}

void LiveMotion::warp(Frame frame, const unsigned char * source, unsigned char * result,
                      int width, int height, float amount) const {
    const Field & field = frame == Frame::Current ? current : previous;
    if (field.x.empty() || amount <= 0.0f) {
        std::copy(source, source + static_cast<size_t>(width) * height * 3, result);
        return;
    }

    const float toFieldX = static_cast<float>(kWidth) / width;
    const float toFieldY = static_cast<float>(kHeight) / height;
    const float scaleX = amount / toFieldX;
    const float scaleY = amount / toFieldY;
    for (int y = 0; y < height; ++y) {
        const float fieldY = (y + 0.5f) * toFieldY - 0.5f;
        for (int x = 0; x < width; ++x) {
            const float fieldX = (x + 0.5f) * toFieldX - 0.5f;
            const float fromX = std::clamp(
                x + sample(field.x, kWidth, kHeight, fieldX, fieldY) * scaleX, 0.0f, width - 1.001f);
            const float fromY = std::clamp(
                y + sample(field.y, kWidth, kHeight, fieldX, fieldY) * scaleY, 0.0f, height - 1.001f);
            const int x0 = static_cast<int>(fromX);
            const int y0 = static_cast<int>(fromY);
            const float mixX = fromX - x0;
            const float mixY = fromY - y0;
            const unsigned char * top = source + (static_cast<size_t>(y0) * width + x0) * 3;
            const unsigned char * bottom = top + static_cast<size_t>(width) * 3;
            unsigned char * out = result + (static_cast<size_t>(y) * width + x) * 3;
            for (int channel = 0; channel < 3; ++channel) {
                const float a = top[channel] + (top[channel + 3] - top[channel]) * mixX;
                const float b = bottom[channel] + (bottom[channel + 3] - bottom[channel]) * mixX;
                out[channel] = static_cast<unsigned char>(a + (b - a) * mixY + 0.5f);
            }
        }
    }
}
