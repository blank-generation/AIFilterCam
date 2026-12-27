#include "FaceMask.h"

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <algorithm>
#include <array>
#include <cmath>

// The parts of the Vision API used here. Importing <Vision/Vision.h> fails because
// it needs Apple's <simd/...> headers, which openFrameworks' glm folder shadows.
@interface VNFaceObservation : NSObject
@property (readonly) CGRect boundingBox;
@end

@interface VNDetectFaceRectanglesRequest : NSObject
@property (readonly, copy) NSArray<VNFaceObservation *> * results;
@end

@interface VNImageRequestHandler : NSObject
- (instancetype)initWithCGImage:(CGImageRef)image
                    orientation:(CGImagePropertyOrientation)orientation
                        options:(NSDictionary *)options;
- (BOOL)performRequests:(NSArray *)requests error:(NSError **)error;
@end

namespace {
// Vision's box covers eyebrows to chin; grow it to include forehead and ears.
constexpr float kPadding = 1.7f;
constexpr float kFeatherStart = 0.8f;
constexpr int kCells = 3;

void blurEllipse(unsigned char * pixels, int width, int height,
                 float centerX, float centerY, float radiusX, float radiusY) {
    const int left = std::clamp(static_cast<int>(centerX - radiusX), 0, width);
    const int right = std::clamp(static_cast<int>(centerX + radiusX) + 1, 0, width);
    const int top = std::clamp(static_cast<int>(centerY - radiusY), 0, height);
    const int bottom = std::clamp(static_cast<int>(centerY + radiusY) + 1, 0, height);
    if (right - left < kCells || bottom - top < kCells) {
        return;
    }

    // Average the area into a tiny grid, then stretch it back smoothly.
    std::array<std::array<std::array<float, 3>, kCells>, kCells> cells{};
    std::array<std::array<int, kCells>, kCells> counts{};
    for (int y = top; y < bottom; ++y) {
        const int cellY = (y - top) * kCells / (bottom - top);
        for (int x = left; x < right; ++x) {
            const int cellX = (x - left) * kCells / (right - left);
            const unsigned char * pixel = pixels + (static_cast<size_t>(y) * width + x) * 3;
            for (int channel = 0; channel < 3; ++channel) {
                cells[cellY][cellX][channel] += pixel[channel];
            }
            ++counts[cellY][cellX];
        }
    }
    for (int y = 0; y < kCells; ++y) {
        for (int x = 0; x < kCells; ++x) {
            for (float & value : cells[y][x]) {
                value /= counts[y][x];
            }
        }
    }

    for (int y = top; y < bottom; ++y) {
        const float gridY = std::clamp(
            (y - top + 0.5f) * kCells / (bottom - top) - 0.5f, 0.0f, kCells - 1.0f);
        const int y0 = std::min(static_cast<int>(gridY), kCells - 2);
        const float mixY = gridY - y0;
        for (int x = left; x < right; ++x) {
            const float distance = std::hypot((x - centerX) / radiusX,
                                              (y - centerY) / radiusY);
            const float alpha = std::clamp(
                (1.0f - distance) / (1.0f - kFeatherStart), 0.0f, 1.0f);
            if (alpha <= 0.0f) {
                continue;
            }
            const float gridX = std::clamp(
                (x - left + 0.5f) * kCells / (right - left) - 0.5f, 0.0f, kCells - 1.0f);
            const int x0 = std::min(static_cast<int>(gridX), kCells - 2);
            const float mixX = gridX - x0;
            unsigned char * pixel = pixels + (static_cast<size_t>(y) * width + x) * 3;
            for (int channel = 0; channel < 3; ++channel) {
                const float lower = std::lerp(cells[y0][x0][channel],
                                              cells[y0][x0 + 1][channel], mixX);
                const float upper = std::lerp(cells[y0 + 1][x0][channel],
                                              cells[y0 + 1][x0 + 1][channel], mixX);
                pixel[channel] = static_cast<unsigned char>(std::lerp(
                    static_cast<float>(pixel[channel]), std::lerp(lower, upper, mixY), alpha));
            }
        }
    }
}
}

int FaceMask::apply(unsigned char * pixels, int width, int height) {
    std::vector<Face> faces;
    @autoreleasepool {
        const size_t rowBytes = static_cast<size_t>(width) * 3;
        CGDataProviderRef provider = CGDataProviderCreateWithData(
            nullptr, pixels, rowBytes * height, nullptr);
        CGColorSpaceRef colorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGImageRef image = CGImageCreate(
            width, height, 8, 24, rowBytes, colorSpace,
            static_cast<CGBitmapInfo>(kCGImageAlphaNone), provider, nullptr, false,
            kCGRenderingIntentDefault);
        CGColorSpaceRelease(colorSpace);
        CGDataProviderRelease(provider);
        if (image == nullptr) {
            return -1;
        }

        VNDetectFaceRectanglesRequest * request =
            [[VNDetectFaceRectanglesRequest alloc] init];
        VNImageRequestHandler * handler = [[VNImageRequestHandler alloc]
            initWithCGImage:image
                orientation:kCGImagePropertyOrientationUp
                    options:@{}];
        const BOOL succeeded = [handler performRequests:@[request] error:nil];
        if (succeeded) {
            for (VNFaceObservation * face in request.results) {
                // Vision measures from the bottom-left corner.
                const CGRect box = face.boundingBox;
                faces.push_back({static_cast<float>(box.origin.x * width),
                                 static_cast<float>((1.0 - CGRectGetMaxY(box)) * height),
                                 static_cast<float>(box.size.width * width),
                                 static_cast<float>(box.size.height * height)});
            }
        }
#if !__has_feature(objc_arc)
        [handler release];
        [request release];
#endif
        CGImageRelease(image);
        if (!succeeded) {
            return -1;
        }
    }

    // Reuse the last positions for one frame so a single miss doesn't flash a face.
    const std::vector<Face> & hidden = faces.empty() ? previousFaces : faces;
    for (const Face & face : hidden) {
        blurEllipse(pixels, width, height,
                    face.x + face.width * 0.5f, face.y + face.height * 0.5f,
                    face.width * 0.5f * kPadding, face.height * 0.5f * kPadding);
    }
    const int count = static_cast<int>(hidden.size());
    previousFaces = std::move(faces);
    return count;
}
