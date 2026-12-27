#pragma once

#include <vector>

// Finds faces with Apple's Vision framework and blurs them beyond recognition,
// so the image model has no facial features to follow.
class FaceMask {
public:
    // Pixels are tightly packed RGB with the top row first. Returns the
    // number of faces hidden, or -1 if detection failed.
    int apply(unsigned char * pixels, int width, int height);

private:
    struct Face {
        float x, y, width, height;
    };

    std::vector<Face> previousFaces;
};
