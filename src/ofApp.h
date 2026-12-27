#pragma once

#include "ofMain.h"
#include "ofxGui.h"
#include "ofxSyphon.h"
#include "FaceMask.h"
#include "LiveMotion.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

class ofApp : public ofBaseApp {
public:
    void setup() override;
    void update() override;
    void draw() override;
    void exit() override;

    void keyPressed(int key) override;
    void windowResized(int w, int h) override;

private:
    void refreshSources();
    void selectSource(int index);
    void selectNextSource();
    bool updateWebcam();
    bool updateSyphon();
    void trackMotion();
    bool hasSource() const;
    void startInference();
    void inferenceLoop(std::string modelPath);
    void queueInference();
    void consumeInferenceOutput();
    void updateDisplayPixels();
    void applyTransition(const ofPixels & previous, const ofPixels & current,
                         ofPixels & result, float progress, int mode,
                         float warp) const;
    void setInferenceStatus(std::string status);
    std::string getInferenceStatus() const;
    void drawPreview(const ofTexture & texture, const ofRectangle & bounds,
                     const std::string & label) const;

    static constexpr int kModelWidth = 640;
    static constexpr int kModelHeight = 384;

    ofxSyphonServerDirectory directory;
    ofxSyphonClient inputClient;
    ofxSyphonServer outputServer;
    ofVideoGrabber webcam;
    bool webcamOpen = false;
    ofFbo inputFbo;
    ofFbo motionFbo;
    ofPixels motionPixels;
    LiveMotion motion;
    ofTexture displayTexture;
    ofPixels inputPixels;
    ofPixels currentAiPixels;
    ofPixels previousAiPixels;
    ofPixels movedCurrentPixels;
    ofPixels movedPreviousPixels;
    ofPixels displayPixels;

    std::vector<ofxSyphonServerDescription> sources;
    int sourceIndex = -1;
    std::string selectedSourceId;
    bool hasInputFrame = false;
    bool hasAiFrame = false;
    bool hasPreviousAi = false;
    uint64_t transitionStartMs = 0;

    ofxPanel controls;
    ofParameter<std::string> prompt;
    ofParameter<float> strength;
    ofParameter<int> steps;
    ofParameter<int> seed;
    ofParameter<float> smoothing;
    ofParameter<float> liveMotion;
    ofParameter<float> transitionDuration;
    ofParameter<float> transitionWarp;
    ofParameter<int> transitionMode;
    ofParameter<bool> enabled;
    ofParameter<bool> useWebcam;
    ofParameter<bool> hideFaces;
    ofxButton nextSourceButton;

    std::thread inferenceThread;
    mutable std::mutex inferenceMutex;
    std::condition_variable inferenceCondition;
    std::vector<unsigned char> pendingInput;
    std::vector<unsigned char> latestOutput;
    std::vector<unsigned char> previousOutput;
    std::string pendingPrompt;
    float pendingStrength = 0.65f;
    float pendingSmoothing = 0.15f;
    int pendingSteps = 4;
    int pendingSeed = 42;
    bool pendingHideFaces = false;
    std::string inferenceStatus = "Core ML model not started";
    bool inferenceRequested = false;
    bool outputReady = false;
    bool stopInference = false;
    std::atomic<bool> modelReady = false;
    std::atomic<bool> inferenceBusy = false;
    std::atomic<float> inferenceSeconds = 0.0f;
    std::atomic<int> hiddenFaces = 0;
    bool hideControls = false;
};
