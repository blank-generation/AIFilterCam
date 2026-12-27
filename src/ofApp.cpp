#include "ofApp.h"

#include <algorithm>
#include <chrono>
#include <cmath>

extern "C" {
void * SDCreate(const char * resourcePath, int computeUnits);
void SDSetConfig(void * plugin, const char * prompt, int scheduler,
                 int stepCount, int seed, float guidanceScale);
void SDGenerateFromImage(void * plugin, const unsigned char * image,
                         int width, int height, float strength);
const unsigned char * SDGetImage(void * plugin);
void SDDestroy(void * plugin);
}

namespace {
const std::string kPublicOutputName = "AIFilterCam Output";
constexpr int kCpuAndGpu = 1;
constexpr int kLcmScheduler = 2;
constexpr int kWebcamWidth = 1280;
constexpr int kWebcamHeight = 720;

bool isInternalServer(const ofxSyphonServerDescription & server) {
    return server.serverName == kPublicOutputName;
}

std::string sourceId(const ofxSyphonServerDescription & server) {
    return server.appName + "\n" + server.serverName;
}
}

void ofApp::setup() {
    ofSetWindowTitle("AIFilterCam");
    ofSetFrameRate(60);
    ofSetVerticalSync(true);
    ofBackground(10);

    directory.setup();
    inputClient.setup();
    outputServer.setName(kPublicOutputName);

    ofFbo::Settings fboSettings;
    fboSettings.width = kModelWidth;
    fboSettings.height = kModelHeight;
    fboSettings.internalformat = GL_RGB;
    fboSettings.textureTarget = GL_TEXTURE_RECTANGLE_ARB;
    fboSettings.useDepth = false;
    fboSettings.useStencil = false;
    inputFbo.allocate(fboSettings);
    fboSettings.width = LiveMotion::kInputWidth;
    fboSettings.height = LiveMotion::kInputHeight;
    motionFbo.allocate(fboSettings);
    motion.reset();

    controls.setup("AI FILTER CAM");
    controls.setWidthElements(300);
    controls.add(prompt.set("prompt", "expressive oil painting, rich texture"));
    controls.add(strength.set("strength", 0.65f, 0.25f, 0.95f));
    controls.add(steps.set("steps", 2, 1, 4));
    controls.add(seed.set("seed", 42, 0, 999999));
    controls.add(smoothing.set("temporal blend", 0.0f, 0.0f, 0.90f));
    controls.add(liveMotion.set("live motion", 1.0f, 0.0f, 1.0f));
    controls.add(transitionDuration.set("transition (s)", 0.15f, 0.0f, 1.5f));
    controls.add(transitionWarp.set("transition warp", 0.55f, 0.0f, 1.0f));
    controls.add(transitionMode.set("transition mode", 1, 0, 2));
    controls.add(enabled.set("AI enabled", true));
    controls.add(useWebcam.set("use webcam", false));
    controls.add(hideFaces.set("hide faces", false));
    controls.add(nextSourceButton.setup("next Syphon source"));
    nextSourceButton.addListener(this, &ofApp::selectNextSource);

    refreshSources();
    startInference();
}

void ofApp::update() {
    refreshSources();
    const bool webcamFrame = updateWebcam();
    const bool newFrame = webcamFrame || updateSyphon();
    if (newFrame) {
        hasInputFrame = true;
        trackMotion();
    }
    // Take the finished AI frame before sending the next one, so each keeps the
    // motion measured since its own source frame.
    consumeInferenceOutput();
    if (newFrame) {
        queueInference();
    }
    updateDisplayPixels();
}

bool ofApp::updateSyphon() {
    if (webcamOpen || sourceIndex < 0 || !inputClient.lockTexture()) {
        return false;
    }
    auto & inputTexture = inputClient.getTexture();
    inputFbo.begin();
    ofClear(0, 0, 0, 255);
    ofSetColor(255);
    inputTexture.draw(0, 0, kModelWidth, kModelHeight);
    inputFbo.end();
    inputClient.unlockTexture();
    return true;
}

void ofApp::trackMotion() {
    if (!enabled || liveMotion <= 0.0f) {
        motion.reset();
        return;
    }
    motionFbo.begin();
    ofClear(0, 0, 0, 255);
    ofSetColor(255);
    inputFbo.draw(0, 0, LiveMotion::kInputWidth, LiveMotion::kInputHeight);
    motionFbo.end();
    motionFbo.readToPixels(motionPixels);
    if (motionPixels.getNumChannels() == 3) {
        motion.track(motionPixels.getData());
    }
}

void ofApp::draw() {
    ofBackgroundGradient(ofColor(22, 24, 29), ofColor(7, 8, 11), OF_GRADIENT_CIRCULAR);

    const float gutter = 22.0f;
    const float controlsWidth = hideControls ? 0.0f : 320.0f;
    const float availableWidth = ofGetWidth() - controlsWidth - gutter * 3.0f;
    const float previewWidth = std::max(160.0f, availableWidth * 0.5f);
    const float previewHeight = std::min(previewWidth, ofGetHeight() - gutter * 3.0f - 42.0f);
    const ofRectangle inputBounds(gutter, 58.0f, previewWidth, previewHeight);
    const ofRectangle outputBounds(gutter * 2.0f + previewWidth, 58.0f, previewWidth, previewHeight);

    ofSetColor(238);
    ofDrawBitmapString(webcamOpen ? "WEBCAM IN" : "SYPHON IN", inputBounds.x, 35);
    ofDrawBitmapString(enabled ? "AI OUTPUT" : "BYPASS OUTPUT", outputBounds.x, 35);

    if (hasSource() && hasInputFrame) {
        drawPreview(inputFbo.getTexture(), inputBounds, "Waiting for source frame");
    } else {
        ofSetColor(70);
        ofDrawRectangle(inputBounds);
        ofSetColor(190);
        std::string message = "No Syphon source found. Press W to use the webcam";
        if (webcamOpen) {
            message = "Waiting for the webcam. Check camera permission";
        } else if (sourceIndex >= 0) {
            message = "Source selected; waiting for first frame";
        }
        ofDrawBitmapString(message, inputBounds.x + 18, inputBounds.y + 28);
    }

    if (enabled && hasAiFrame && displayTexture.isAllocated()) {
        drawPreview(displayTexture, outputBounds, "Waiting for Core ML");
        outputServer.publishTexture(&displayTexture);
    }

    if (!enabled || !hasAiFrame) {
        if (hasInputFrame) {
            drawPreview(inputFbo.getTexture(), outputBounds,
                        enabled ? getInferenceStatus() : "Bypassed");
            outputServer.publishTexture(&inputFbo.getTexture());
        } else {
            ofSetColor(5, 6, 8);
            ofDrawRectangle(outputBounds);
            ofSetColor(170);
            ofDrawBitmapString("Waiting for input", outputBounds.x + 18, outputBounds.y + 28);
        }
    }

    ofSetColor(170);
    std::string sourceName = "none";
    if (webcamOpen) {
        sourceName = "webcam";
    } else if (sourceIndex >= 0) {
        sourceName = sources[sourceIndex].appName + " / " + sources[sourceIndex].serverName;
    }
    ofDrawBitmapString("Source: " + sourceName, gutter, inputBounds.getBottom() + 26);
    ofDrawBitmapString("Arrows: Syphon source   W: webcam   Space: bypass   Tab: controls", gutter,
                       inputBounds.getBottom() + 48);

    if (!hideControls) {
        controls.setPosition(ofGetWidth() - controlsWidth + 8.0f, 18.0f);
        controls.draw();
        ofSetColor(155);
        std::string status = getInferenceStatus();
        if (inferenceBusy) {
            status = "Generating next AI frame...";
        } else if (hasAiFrame) {
            status = "Last inference: " + ofToString(inferenceSeconds.load(), 2) + " s";
        }
        if (hideFaces) {
            const int faces = hiddenFaces;
            status += faces < 0 ? "\nFace detection failed"
                                : "\nFaces hidden: " + ofToString(faces);
        }
        ofDrawBitmapString("Core ML: " + status + "\nModel: SD-Turbo 640x384\nOutput: AIFilterCam Output",
                           ofGetWidth() - controlsWidth + 10.0f,
                           controls.getShape().getBottom() + 24.0f);
    }
}

void ofApp::exit() {
    nextSourceButton.removeListener(this, &ofApp::selectNextSource);
    {
        std::lock_guard lock(inferenceMutex);
        stopInference = true;
    }
    inferenceCondition.notify_one();
    if (inferenceThread.joinable()) {
        inferenceThread.join();
    }
    webcam.close();
}

void ofApp::keyPressed(int key) {
    if (key == OF_KEY_RIGHT || key == OF_KEY_DOWN) {
        selectNextSource();
    } else if (key == OF_KEY_LEFT || key == OF_KEY_UP) {
        if (!sources.empty()) {
            useWebcam = false;
            selectSource((sourceIndex - 1 + static_cast<int>(sources.size())) %
                         static_cast<int>(sources.size()));
        }
    } else if (key == 'w' || key == 'W') {
        useWebcam = !useWebcam;
    } else if (key == ' ') {
        enabled = !enabled;
    } else if (key == OF_KEY_TAB) {
        hideControls = !hideControls;
    }
}

void ofApp::windowResized(int, int) {
}

void ofApp::refreshSources() {
    std::vector<ofxSyphonServerDescription> refreshed;
    for (const auto & server : directory.getServerList()) {
        if (!isInternalServer(server)) {
            refreshed.push_back(server);
        }
    }

    const bool unchanged = refreshed.size() == sources.size() &&
        std::equal(refreshed.begin(), refreshed.end(), sources.begin());
    if (unchanged) {
        return;
    }

    sources = std::move(refreshed);
    if (sources.empty()) {
        sourceIndex = -1;
        selectedSourceId.clear();
        return;
    }

    const auto selected = std::find_if(sources.begin(), sources.end(), [this](const auto & server) {
        return sourceId(server) == selectedSourceId;
    });
    selectSource(selected == sources.end() ? 0 : static_cast<int>(selected - sources.begin()));
}

void ofApp::selectSource(int index) {
    if (sources.empty()) {
        sourceIndex = -1;
        return;
    }

    sourceIndex = ofClamp(index, 0, static_cast<int>(sources.size()) - 1);
    if (!webcamOpen) {
        hasInputFrame = false;
        motion.reset();
    }
    inputClient.set(sources[sourceIndex]);
    selectedSourceId = sourceId(sources[sourceIndex]);
}

void ofApp::selectNextSource() {
    if (!sources.empty()) {
        useWebcam = false;
        selectSource((sourceIndex + 1) % static_cast<int>(sources.size()));
    }
}

bool ofApp::hasSource() const {
    return webcamOpen || sourceIndex >= 0;
}

bool ofApp::updateWebcam() {
    if (useWebcam != webcamOpen) {
        hasInputFrame = false;
        motion.reset();
        if (webcamOpen) {
            webcam.close();
            webcamOpen = false;
        } else if (webcam.setup(kWebcamWidth, kWebcamHeight)) {
            webcamOpen = true;
        } else {
            ofLogError("AIFilterCam") << "could not open the webcam";
            webcam.close();
            useWebcam = false;
        }
    }
    if (!webcamOpen) {
        return false;
    }

    webcam.update();
    if (!webcam.isFrameNew()) {
        return false;
    }

    // Crop the center to the model's aspect ratio instead of stretching it.
    const float width = webcam.getWidth();
    const float height = webcam.getHeight();
    const float scale = std::max(kModelWidth / width, kModelHeight / height);
    const float cropWidth = kModelWidth / scale;
    const float cropHeight = kModelHeight / scale;
    inputFbo.begin();
    ofClear(0, 0, 0, 255);
    ofSetColor(255);
    webcam.getTexture().drawSubsection(0, 0, kModelWidth, kModelHeight,
                                       (width - cropWidth) * 0.5f,
                                       (height - cropHeight) * 0.5f,
                                       cropWidth, cropHeight);
    inputFbo.end();
    return true;
}

void ofApp::startInference() {
    const std::string modelPath = ofToDataPath("sd-turbo-live", true);
    if (!ofDirectory::doesDirectoryExist(modelPath)) {
        setInferenceStatus("model missing; run setup_coreml.sh");
        return;
    }
    inferenceThread = std::thread(&ofApp::inferenceLoop, this, modelPath);
}

void ofApp::inferenceLoop(std::string modelPath) {
    setInferenceStatus("loading model...");
    void * plugin = SDCreate(modelPath.c_str(), kCpuAndGpu);
    if (plugin == nullptr) {
        setInferenceStatus("failed to load Core ML model");
        return;
    }

    modelReady = true;
    setInferenceStatus("ready");
    FaceMask faceMask;

    while (true) {
        std::vector<unsigned char> source;
        std::string currentPrompt;
        float currentStrength;
        float currentSmoothing;
        int currentSteps;
        int currentSeed;
        bool currentHideFaces;
        {
            std::unique_lock lock(inferenceMutex);
            inferenceCondition.wait(lock, [this] { return stopInference || inferenceRequested; });
            if (stopInference) {
                break;
            }
            source.swap(pendingInput);
            currentPrompt = pendingPrompt;
            currentStrength = pendingStrength;
            currentSmoothing = pendingSmoothing;
            currentSteps = pendingSteps;
            currentSeed = pendingSeed;
            currentHideFaces = pendingHideFaces;
            inferenceRequested = false;
        }

        const auto started = std::chrono::steady_clock::now();
        if (currentHideFaces) {
            hiddenFaces = faceMask.apply(source.data(), kModelWidth, kModelHeight);
        }
        currentStrength = ofClamp(currentStrength, 0.25f, 0.95f);
        currentSteps = std::max(currentSteps,
                                static_cast<int>(std::ceil(1.0f / currentStrength)));
        SDSetConfig(plugin, currentPrompt.c_str(), kLcmScheduler,
                    currentSteps, currentSeed, 1.0f);
        SDGenerateFromImage(plugin, source.data(), kModelWidth, kModelHeight,
                            currentStrength);
        const unsigned char * generated = SDGetImage(plugin);
        if (generated != nullptr) {
            std::vector<unsigned char> output(
                generated, generated + kModelWidth * kModelHeight * 3);
            if (previousOutput.size() == output.size() && currentSmoothing > 0.0f) {
                for (size_t i = 0; i < output.size(); ++i) {
                    output[i] = static_cast<unsigned char>(
                        output[i] * (1.0f - currentSmoothing) +
                        previousOutput[i] * currentSmoothing);
                }
            }
            previousOutput = output;
            {
                std::lock_guard lock(inferenceMutex);
                latestOutput.swap(output);
                outputReady = true;
            }
            const auto elapsed = std::chrono::duration<float>(
                std::chrono::steady_clock::now() - started).count();
            inferenceSeconds = elapsed;
            setInferenceStatus("ready");
        } else {
            setInferenceStatus("generation failed");
        }
        inferenceBusy = false;
    }

    modelReady = false;
    SDDestroy(plugin);
}

void ofApp::queueInference() {
    if (!enabled || !modelReady || inferenceBusy.exchange(true)) {
        return;
    }
    {
        // A result can arrive after this update looked for one; collect it first.
        std::lock_guard lock(inferenceMutex);
        if (outputReady) {
            inferenceBusy = false;
            return;
        }
    }

    inputFbo.readToPixels(inputPixels);
    if (inputPixels.getNumChannels() != 3) {
        inferenceBusy = false;
        setInferenceStatus("input readback was not RGB");
        return;
    }

    {
        std::lock_guard lock(inferenceMutex);
        pendingInput.assign(inputPixels.getData(),
                            inputPixels.getData() + inputPixels.size());
        pendingPrompt = prompt;
        pendingStrength = strength;
        pendingSmoothing = smoothing;
        pendingSteps = steps;
        pendingSeed = seed;
        pendingHideFaces = hideFaces;
        inferenceRequested = true;
    }
    motion.sourceCaptured();
    inferenceCondition.notify_one();
}

void ofApp::consumeInferenceOutput() {
    std::vector<unsigned char> output;
    {
        std::lock_guard lock(inferenceMutex);
        if (!outputReady) {
            return;
        }
        output.swap(latestOutput);
        outputReady = false;
    }

    // The model reads and returns rows top-down, the same as openFrameworks.
    ofPixels frame;
    frame.setFromPixels(output.data(), kModelWidth, kModelHeight, OF_PIXELS_RGB);

    if (hasAiFrame) {
        previousAiPixels = currentAiPixels;
        hasPreviousAi = true;
    }
    currentAiPixels = std::move(frame);
    motion.resultReceived();
    transitionStartMs = ofGetElapsedTimeMillis();
    hasAiFrame = true;
}

void ofApp::updateDisplayPixels() {
    if (!hasAiFrame || !currentAiPixels.isAllocated()) {
        return;
    }

    float progress = 1.0f;
    if (hasPreviousAi && transitionDuration > 0.0f) {
        const uint64_t elapsed = ofGetElapsedTimeMillis() - transitionStartMs;
        progress = static_cast<float>(elapsed) / (transitionDuration * 1000.0f);
    }

    movedCurrentPixels.allocate(kModelWidth, kModelHeight, OF_PIXELS_RGB);
    motion.warp(LiveMotion::Frame::Current, currentAiPixels.getData(),
                movedCurrentPixels.getData(), kModelWidth, kModelHeight, liveMotion);
    if (hasPreviousAi && progress < 1.0f) {
        movedPreviousPixels.allocate(kModelWidth, kModelHeight, OF_PIXELS_RGB);
        motion.warp(LiveMotion::Frame::Previous, previousAiPixels.getData(),
                    movedPreviousPixels.getData(), kModelWidth, kModelHeight, liveMotion);
        applyTransition(movedPreviousPixels, movedCurrentPixels, displayPixels,
                        progress, transitionMode, transitionWarp);
    } else {
        hasPreviousAi = false;
        displayPixels = movedCurrentPixels;
    }

    displayTexture.loadData(displayPixels);
}

void ofApp::applyTransition(const ofPixels & previous, const ofPixels & current,
                            ofPixels & result, float progress, int mode,
                            float warp) const {
    const int width = current.getWidth();
    const int height = current.getHeight();
    if (result.getWidth() != width || result.getHeight() != height ||
        result.getNumChannels() != 3) {
        result.allocate(width, height, OF_PIXELS_RGB);
    }
    if (previous.getWidth() != width || previous.getHeight() != height) {
        result = current;
        return;
    }

    const float p = ofClamp(progress, 0.0f, 1.0f);
    const unsigned char * from = previous.getData();
    const unsigned char * to = current.getData();
    unsigned char * out = result.getData();

    for (int y = 0; y < height; ++y) {
        float mix;
        float shift = 0.0f;

        if (mode == 0) {
            // Crossfade.
            mix = p;
        } else if (mode == 2) {
            // Top-to-bottom soft wipe with a lateral smear.
            const float edge = 0.3f;
            const float row = static_cast<float>(y) / static_cast<float>(height - 1);
            mix = ofClamp((p * (1.0f + edge) - row) / edge, 0.0f, 1.0f);
            shift = warp * 28.0f * std::sin(mix * PI);
        } else {
            // Staggered band dissolve: rows flip in sequence with a
            // horizontal displacement that peaks mid-transition.
            const float spread = 0.7f;
            const float rowDelay =
                (static_cast<float>(y) / static_cast<float>(height - 1)) * spread;
            float local = p * (1.0f + spread) - rowDelay;
            local = ofClamp(local, 0.0f, 1.0f);
            mix = local * local * (3.0f - 2.0f * local);
            const float direction = (y % 2 == 0) ? 1.0f : -1.0f;
            shift = warp * 52.0f * std::sin(mix * PI) * direction;
        }

        const unsigned char * rowFrom = from + static_cast<size_t>(y) * width * 3;
        const unsigned char * rowTo = to + static_cast<size_t>(y) * width * 3;
        unsigned char * rowOut = out + static_cast<size_t>(y) * width * 3;
        const float inverse = 1.0f - mix;

        for (int x = 0; x < width; ++x) {
            const int sampleFrom = ofClamp(
                static_cast<int>(std::lround(x + shift)), 0, width - 1);
            const int sampleTo = ofClamp(
                static_cast<int>(std::lround(x - shift)), 0, width - 1);
            for (int channel = 0; channel < 3; ++channel) {
                rowOut[x * 3 + channel] = static_cast<unsigned char>(
                    rowFrom[sampleFrom * 3 + channel] * inverse +
                    rowTo[sampleTo * 3 + channel] * mix);
            }
        }
    }
}

void ofApp::setInferenceStatus(std::string status) {
    std::lock_guard lock(inferenceMutex);
    inferenceStatus = std::move(status);
}

std::string ofApp::getInferenceStatus() const {
    std::lock_guard lock(inferenceMutex);
    return inferenceStatus;
}

void ofApp::drawPreview(const ofTexture & texture, const ofRectangle & bounds,
                        const std::string & fallback) const {
    ofSetColor(5, 6, 8);
    ofDrawRectangle(bounds);
    if (!texture.isAllocated()) {
        ofSetColor(170);
        ofDrawBitmapString(fallback, bounds.x + 18, bounds.y + 28);
        return;
    }

    const float scale = std::min(bounds.width / texture.getWidth(),
                                 bounds.height / texture.getHeight());
    const float width = texture.getWidth() * scale;
    const float height = texture.getHeight() * scale;
    ofSetColor(255);
    texture.draw(bounds.x + (bounds.width - width) * 0.5f,
                 bounds.y + (bounds.height - height) * 0.5f,
                 width, height);
    ofNoFill();
    ofSetColor(70);
    ofDrawRectangle(bounds);
    ofFill();
}
