#include <jni.h>
#include <android/log.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "rknn_api.h"

namespace {

constexpr char kTag[] = "GestureService-RKNN";
constexpr int kKeypointCount = 17;
constexpr int kResultSize = 6 + kKeypointCount * 3;
constexpr int kDflBins = 16;
constexpr float kConfidenceThreshold = 0.35f;
constexpr float kNmsThreshold = 0.45f;

struct RuntimeState {
    rknn_context context = 0;
    rknn_input_output_num io{};
    rknn_tensor_attr input{};
    std::vector<rknn_tensor_attr> outputs;
    int modelWidth = 640;
    int modelHeight = 640;
    std::string sdkVersion;
    std::string error;
    std::vector<uint8_t> rgb;
    bool hasPreviousPresenter = false;
    float previousLeft = 0.0f;
    float previousTop = 0.0f;
    float previousRight = 0.0f;
    float previousBottom = 0.0f;
};

struct Detection {
    float left;
    float top;
    float right;
    float bottom;
    float score;
    int keypointIndex;
};

RuntimeState gState;
std::mutex gMutex;

void setError(const std::string& error) {
    gState.error = error;
    __android_log_print(ANDROID_LOG_ERROR, kTag, "%s", error.c_str());
}

float sigmoid(float value) {
    return 1.0f / (1.0f + std::exp(-value));
}

float halfToFloat(uint16_t value) {
    uint32_t sign = static_cast<uint32_t>(value & 0x8000u) << 16u;
    uint32_t exponent = (value >> 10u) & 0x1fu;
    uint32_t mantissa = value & 0x03ffu;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int shift = 0;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1u;
                shift++;
            }
            mantissa &= 0x03ffu;
            bits = sign | static_cast<uint32_t>(127 - 15 - shift) << 23u | mantissa << 13u;
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | mantissa << 13u;
    } else {
        bits = sign | (exponent + 112u) << 23u | mantissa << 13u;
    }
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

float tensorValue(const rknn_output& output, const rknn_tensor_attr& attr, int index) {
    switch (attr.type) {
        case RKNN_TENSOR_INT8:
            return (static_cast<float>(static_cast<const int8_t*>(output.buf)[index]) - attr.zp) * attr.scale;
        case RKNN_TENSOR_UINT8:
            return (static_cast<float>(static_cast<const uint8_t*>(output.buf)[index]) - attr.zp) * attr.scale;
        case RKNN_TENSOR_FLOAT16:
            return halfToFloat(static_cast<const uint16_t*>(output.buf)[index]);
        case RKNN_TENSOR_FLOAT32:
            return static_cast<const float*>(output.buf)[index];
        default:
            return 0.0f;
    }
}

int totalKeypointArea(const std::vector<rknn_tensor_attr>& attributes) {
    if (attributes.size() == 4) {
        return static_cast<int>(attributes[3].n_elems / (kKeypointCount * 3));
    }
    if (attributes.size() != 6) return 0;
    int total = 0;
    for (size_t i = 3; i < attributes.size(); ++i) {
        if (attributes[i].n_dims < 4) return 0;
        total += static_cast<int>(attributes[i].dims[2] * attributes[i].dims[3]);
    }
    return total;
}

float keypointValue(const Detection& detection, int point, int component,
                    const std::vector<rknn_output>& outputs,
                    const std::vector<rknn_tensor_attr>& attributes,
                    int modelWidth, int modelHeight) {
    if (point < 0 || point >= kKeypointCount || component < 0 || component >= 3
        || detection.keypointIndex < 0 || outputs.size() != attributes.size()) {
        return 0.0f;
    }
    if (outputs.size() == 4) {
        int area = totalKeypointArea(attributes);
        if (detection.keypointIndex >= area) return 0.0f;
        int base = point * 3 * area;
        return tensorValue(outputs[3], attributes[3],
                           base + area * component + detection.keypointIndex);
    }
    if (outputs.size() != 6) return 0.0f;

    int localIndex = detection.keypointIndex;
    for (size_t outputIndex = 3; outputIndex < outputs.size(); ++outputIndex) {
        const rknn_tensor_attr& attr = attributes[outputIndex];
        if (attr.n_dims < 4 || attr.fmt != RKNN_TENSOR_NCHW || attr.dims[1] != kKeypointCount * 3) {
            return 0.0f;
        }
        int gridHeight = static_cast<int>(attr.dims[2]);
        int gridWidth = static_cast<int>(attr.dims[3]);
        int area = gridHeight * gridWidth;
        if (localIndex >= area) {
            localIndex -= area;
            continue;
        }
        int channel = point * 3 + component;
        float raw = tensorValue(outputs[outputIndex], attr, channel * area + localIndex);
        if (component == 2) return sigmoid(raw);
        int gridCoordinate = component == 0 ? localIndex % gridWidth : localIndex / gridWidth;
        float stride = component == 0
                ? static_cast<float>(modelWidth) / static_cast<float>(gridWidth)
                : static_cast<float>(modelHeight) / static_cast<float>(gridHeight);
        // Rockchip YOLOv8-Pose export decodes xy as
        // (raw * 2 + (anchor - 0.5)) * stride. The anchor centers are x/y + 0.5.
        return (raw * 2.0f + static_cast<float>(gridCoordinate)) * stride;
    }
    return 0.0f;
}

float softmaxExpectation(const rknn_output& output, const rknn_tensor_attr& attr,
                         int startChannel, int area, int offset) {
    std::array<float, kDflBins> values{};
    float maximum = -1e30f;
    for (int i = 0; i < kDflBins; ++i) {
        values[i] = tensorValue(output, attr, (startChannel + i) * area + offset);
        maximum = std::max(maximum, values[i]);
    }
    float denominator = 0.0f;
    float numerator = 0.0f;
    for (int i = 0; i < kDflBins; ++i) {
        float e = std::exp(values[i] - maximum);
        denominator += e;
        numerator += e * static_cast<float>(i);
    }
    return denominator > 0.0f ? numerator / denominator : 0.0f;
}

float intersectionOverUnion(const Detection& a, const Detection& b) {
    float left = std::max(a.left, b.left);
    float top = std::max(a.top, b.top);
    float right = std::min(a.right, b.right);
    float bottom = std::min(a.bottom, b.bottom);
    float intersection = std::max(0.0f, right - left) * std::max(0.0f, bottom - top);
    float areaA = std::max(0.0f, a.right - a.left) * std::max(0.0f, a.bottom - a.top);
    float areaB = std::max(0.0f, b.right - b.left) * std::max(0.0f, b.bottom - b.top);
    float total = areaA + areaB - intersection;
    return total > 0.0f ? intersection / total : 0.0f;
}

void decodeHead(const rknn_output& output, const rknn_tensor_attr& attr,
                int modelWidth, int modelHeight, int keypointOffset,
                std::vector<Detection>& detections) {
    if (attr.n_dims < 4) return;
    int gridHeight = static_cast<int>(attr.dims[2]);
    int gridWidth = static_cast<int>(attr.dims[3]);
    int channels = static_cast<int>(attr.dims[1]);
    if (gridHeight <= 0 || gridWidth <= 0 || channels < 65) return;
    int area = gridHeight * gridWidth;
    float strideX = static_cast<float>(modelWidth) / static_cast<float>(gridWidth);
    float strideY = static_cast<float>(modelHeight) / static_cast<float>(gridHeight);
    for (int y = 0; y < gridHeight; ++y) {
        for (int x = 0; x < gridWidth; ++x) {
            int offset = y * gridWidth + x;
            float score = sigmoid(tensorValue(output, attr, 64 * area + offset));
            if (score < kConfidenceThreshold) continue;
            float leftDistance = softmaxExpectation(output, attr, 0, area, offset);
            float topDistance = softmaxExpectation(output, attr, 16, area, offset);
            float rightDistance = softmaxExpectation(output, attr, 32, area, offset);
            float bottomDistance = softmaxExpectation(output, attr, 48, area, offset);
            float centerX = static_cast<float>(x) + 0.5f;
            float centerY = static_cast<float>(y) + 0.5f;
            detections.push_back({
                    (centerX - leftDistance) * strideX,
                    (centerY - topDistance) * strideY,
                    (centerX + rightDistance) * strideX,
                    (centerY + bottomDistance) * strideY,
                    score,
                    keypointOffset + offset});
        }
    }
}

struct ArmQuality {
    float visibility;
    float readiness;
    float headVisibility;
    float shoulderVisibility;
};

ArmQuality armQuality(const Detection& detection,
                      const std::vector<rknn_output>& outputs,
                      const std::vector<rknn_tensor_attr>& attributes,
                      int modelWidth, int modelHeight) {
    int keypointArea = totalKeypointArea(attributes);
    if (detection.keypointIndex < 0 || detection.keypointIndex >= keypointArea) {
        return {0.0f, 0.0f, 0.0f, 0.0f};
    }
    auto value = [&](int point, int component) {
        return keypointValue(detection, point, component, outputs, attributes,
                             modelWidth, modelHeight);
    };
    auto evaluateArm = [&](int shoulder, int elbow, int wrist) {
        float visibility = std::min(std::clamp(value(shoulder, 2), 0.0f, 1.0f),
                                    std::min(std::clamp(value(elbow, 2), 0.0f, 1.0f),
                                             std::clamp(value(wrist, 2), 0.0f, 1.0f)));
        float dx = std::abs(value(wrist, 0) - value(elbow, 0));
        float dy = std::abs(value(wrist, 1) - value(elbow, 1));
        float angle = std::atan2(dy, std::max(dx, 0.001f)) * 180.0f / 3.14159265f;
        float angleScore = std::clamp((angle - 50.0f) / 30.0f, 0.0f, 1.0f);
        // A presenter starts from a raised/near-vertical forearm. Allow a little
        // perspective error, but reject a wrist clearly below the elbow.
        float raisedScore = value(wrist, 1) <= value(elbow, 1) + modelHeight * 0.08f ? 1.0f : 0.2f;
        return ArmQuality{visibility, visibility * angleScore * raisedScore, 0.0f, 0.0f};
    };
    ArmQuality left = evaluateArm(5, 7, 9);
    ArmQuality right = evaluateArm(6, 8, 10);
    float headVisibility = std::max(std::clamp(value(0, 2), 0.0f, 1.0f),
                                    std::max(std::clamp(value(1, 2), 0.0f, 1.0f),
                                             std::clamp(value(2, 2), 0.0f, 1.0f)));
    float shoulderVisibility = std::min(std::clamp(value(5, 2), 0.0f, 1.0f),
                                        std::clamp(value(6, 2), 0.0f, 1.0f));
    return {std::max(left.visibility, right.visibility),
            std::max(left.readiness, right.readiness),
            headVisibility, shoulderVisibility};
}

const Detection* selectPresenter(std::vector<Detection>& detections, int modelWidth, int modelHeight,
                                 const std::vector<rknn_output>& outputs,
                                 const std::vector<rknn_tensor_attr>& attributes) {
    std::sort(detections.begin(), detections.end(), [](const Detection& a, const Detection& b) {
        return a.score > b.score;
    });
    std::vector<const Detection*> kept;
    for (const Detection& candidate : detections) {
        bool suppressed = false;
        for (const Detection* prior : kept) {
            if (intersectionOverUnion(candidate, *prior) > kNmsThreshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) kept.push_back(&candidate);
    }
    const Detection* best = nullptr;
    float bestRank = -1.0f;
    Detection previous{gState.previousLeft, gState.previousTop,
                       gState.previousRight, gState.previousBottom, 1.0f, 0};
    for (const Detection* detection : kept) {
        float width = std::max(0.0f, detection->right - detection->left);
        float height = std::max(0.0f, detection->bottom - detection->top);
        float areaRatio = width * height / static_cast<float>(modelWidth * modelHeight);
        if (areaRatio < 0.018f) continue;
        float center = (detection->left + detection->right) * 0.5f / static_cast<float>(modelWidth);
        float centerWeight = 1.0f - 0.12f * std::min(1.0f, std::abs(center - 0.5f) * 2.0f);
        ArmQuality arm = armQuality(*detection, outputs, attributes, modelWidth, modelHeight);
        // Gesture control needs a real, observable upper body. YOLO can otherwise
        // hallucinate a plausible arm from fragments behind a desk or display.
        if (arm.headVisibility < 0.28f || arm.shoulderVisibility < 0.32f
            || arm.visibility < 0.32f) {
            continue;
        }
        float trackingWeight = 1.0f;
        if (gState.hasPreviousPresenter) {
            float overlap = intersectionOverUnion(*detection, previous);
            trackingWeight += 0.40f * overlap;
        }
        // A raised arm is an explicit claim for control. It must be able to beat a
        // larger seated bystander, after which IoU tracking keeps the presenter stable.
        float rank = std::pow(areaRatio, 0.72f)
                     * (0.65f + 0.35f * detection->score)
                     * (0.55f + 0.75f * arm.visibility)
                     * (0.75f + 0.25f * arm.headVisibility)
                     * (1.0f + 2.4f * arm.readiness)
                     * centerWeight * trackingWeight;
        if (rank > bestRank) {
            bestRank = rank;
            best = detection;
        }
    }
    if (best != nullptr) {
        gState.hasPreviousPresenter = true;
        gState.previousLeft = best->left;
        gState.previousTop = best->top;
        gState.previousRight = best->right;
        gState.previousBottom = best->bottom;
    } else {
        gState.hasPreviousPresenter = false;
    }
    return best;
}

uint8_t clampByte(int value) {
    return static_cast<uint8_t>(std::max(0, std::min(255, value)));
}

void yuvToLetterboxedRgb(const uint8_t* yPlane, const uint8_t* uPlane, const uint8_t* vPlane,
                         int sourceWidth, int sourceHeight, int yRowStride,
                         int uRowStride, int uPixelStride, int vRowStride, int vPixelStride,
                         int targetWidth, int targetHeight, std::vector<uint8_t>& rgb,
                         float& scale, int& xPad, int& yPad) {
    scale = std::min(static_cast<float>(targetWidth) / sourceWidth,
                     static_cast<float>(targetHeight) / sourceHeight);
    int resizedWidth = std::max(1, static_cast<int>(std::round(sourceWidth * scale)));
    int resizedHeight = std::max(1, static_cast<int>(std::round(sourceHeight * scale)));
    xPad = (targetWidth - resizedWidth) / 2;
    yPad = (targetHeight - resizedHeight) / 2;
    rgb.assign(static_cast<size_t>(targetWidth) * targetHeight * 3u, 114u);
    for (int dy = 0; dy < resizedHeight; ++dy) {
        int sy = std::min(sourceHeight - 1, static_cast<int>(dy / scale));
        const uint8_t* yRow = yPlane + sy * yRowStride;
        const uint8_t* uRow = uPlane + (sy / 2) * uRowStride;
        const uint8_t* vRow = vPlane + (sy / 2) * vRowStride;
        uint8_t* destination = rgb.data() + (static_cast<size_t>(dy + yPad) * targetWidth + xPad) * 3u;
        for (int dx = 0; dx < resizedWidth; ++dx) {
            int sx = std::min(sourceWidth - 1, static_cast<int>(dx / scale));
            int yValue = static_cast<int>(yRow[sx]);
            int uValue = static_cast<int>(uRow[(sx / 2) * uPixelStride]) - 128;
            int vValue = static_cast<int>(vRow[(sx / 2) * vPixelStride]) - 128;
            int c = std::max(0, yValue - 16);
            destination[dx * 3] = clampByte((298 * c + 409 * vValue + 128) >> 8);
            destination[dx * 3 + 1] = clampByte((298 * c - 100 * uValue - 208 * vValue + 128) >> 8);
            destination[dx * 3 + 2] = clampByte((298 * c + 516 * uValue + 128) >> 8);
        }
    }
}

jfloatArray makeResult(JNIEnv* env, const std::array<float, kResultSize>& values) {
    jfloatArray result = env->NewFloatArray(kResultSize);
    if (result != nullptr) env->SetFloatArrayRegion(result, 0, kResultSize, values.data());
    return result;
}

void releaseLocked() {
    if (gState.context != 0) rknn_destroy(gState.context);
    gState = RuntimeState{};
}

}  // namespace

extern "C" JNIEXPORT jint JNICALL
Java_io_github_technextcoder_gestureservice_RknnPoseNative_init(JNIEnv* env, jclass, jstring modelPath) {
    std::lock_guard<std::mutex> lock(gMutex);
    releaseLocked();
    const char* path = env->GetStringUTFChars(modelPath, nullptr);
    int status = rknn_init(&gState.context, const_cast<char*>(path), 0, 0, nullptr);
    env->ReleaseStringUTFChars(modelPath, path);
    if (status != RKNN_SUCC) {
        setError("rknn_init failed: " + std::to_string(status));
        gState.context = 0;
        return status;
    }
    status = rknn_query(gState.context, RKNN_QUERY_IN_OUT_NUM, &gState.io, sizeof(gState.io));
    if (status != RKNN_SUCC || gState.io.n_input != 1
        || (gState.io.n_output != 4 && gState.io.n_output != 6)) {
        setError("unexpected RKNN model I/O: " + std::to_string(status));
        releaseLocked();
        return status == RKNN_SUCC ? -100 : status;
    }
    gState.input.index = 0;
    status = rknn_query(gState.context, RKNN_QUERY_INPUT_ATTR, &gState.input, sizeof(gState.input));
    if (status != RKNN_SUCC) {
        setError("input query failed: " + std::to_string(status));
        releaseLocked();
        return status;
    }
    if (gState.input.fmt == RKNN_TENSOR_NCHW) {
        gState.modelHeight = static_cast<int>(gState.input.dims[2]);
        gState.modelWidth = static_cast<int>(gState.input.dims[3]);
    } else {
        gState.modelHeight = static_cast<int>(gState.input.dims[1]);
        gState.modelWidth = static_cast<int>(gState.input.dims[2]);
    }
    gState.outputs.resize(gState.io.n_output);
    for (uint32_t i = 0; i < gState.io.n_output; ++i) {
        gState.outputs[i].index = i;
        status = rknn_query(gState.context, RKNN_QUERY_OUTPUT_ATTR, &gState.outputs[i], sizeof(rknn_tensor_attr));
        if (status != RKNN_SUCC) {
            setError("output query failed at " + std::to_string(i) + ": " + std::to_string(status));
            releaseLocked();
            return status;
        }
    }
    int keypointArea = totalKeypointArea(gState.outputs);
    if (keypointArea <= 0) {
        setError("invalid keypoint output layout");
        releaseLocked();
        return -101;
    }
    rknn_set_core_mask(gState.context, RKNN_NPU_CORE_ALL);
    rknn_sdk_version version{};
    if (rknn_query(gState.context, RKNN_QUERY_SDK_VERSION, &version, sizeof(version)) == RKNN_SUCC) {
        gState.sdkVersion = std::string(version.api_version) + " / driver " + version.drv_version;
    } else {
        gState.sdkVersion = "RKNN runtime";
    }
    gState.error.clear();
    __android_log_print(ANDROID_LOG_INFO, kTag,
                        "model ready: %dx%d, %u outputs, keypoints=%s, %s",
                        gState.modelWidth, gState.modelHeight, gState.io.n_output,
                        gState.io.n_output == 6 ? "raw-cv4" : "decoded",
                        gState.sdkVersion.c_str());
    return RKNN_SUCC;
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_io_github_technextcoder_gestureservice_RknnPoseNative_infer(
        JNIEnv* env, jclass, jobject yBuffer, jobject uBuffer, jobject vBuffer,
        jint width, jint height, jint yRowStride, jint uRowStride, jint uPixelStride,
        jint vRowStride, jint vPixelStride) {
    std::lock_guard<std::mutex> lock(gMutex);
    std::array<float, kResultSize> result{};
    auto start = std::chrono::steady_clock::now();
    if (gState.context == 0) {
        setError("model is not initialized");
        return makeResult(env, result);
    }
    auto* yPlane = static_cast<uint8_t*>(env->GetDirectBufferAddress(yBuffer));
    auto* uPlane = static_cast<uint8_t*>(env->GetDirectBufferAddress(uBuffer));
    auto* vPlane = static_cast<uint8_t*>(env->GetDirectBufferAddress(vBuffer));
    if (yPlane == nullptr || uPlane == nullptr || vPlane == nullptr || width <= 0 || height <= 0) {
        setError("invalid camera plane buffers");
        return makeResult(env, result);
    }

    float letterboxScale = 1.0f;
    int xPad = 0;
    int yPad = 0;
    yuvToLetterboxedRgb(yPlane, uPlane, vPlane, width, height, yRowStride,
                        uRowStride, uPixelStride, vRowStride, vPixelStride,
                        gState.modelWidth, gState.modelHeight, gState.rgb,
                        letterboxScale, xPad, yPad);

    rknn_input input{};
    input.index = 0;
    input.buf = gState.rgb.data();
    input.size = static_cast<uint32_t>(gState.rgb.size());
    input.type = RKNN_TENSOR_UINT8;
    input.fmt = RKNN_TENSOR_NHWC;
    input.pass_through = 0;
    int status = rknn_inputs_set(gState.context, 1, &input);
    if (status == RKNN_SUCC) status = rknn_run(gState.context, nullptr);
    std::vector<rknn_output> outputs(gState.io.n_output);
    for (uint32_t i = 0; i < gState.io.n_output; ++i) outputs[i].index = i;
    if (status == RKNN_SUCC) status = rknn_outputs_get(gState.context, gState.io.n_output, outputs.data(), nullptr);
    if (status != RKNN_SUCC) {
        setError("RKNN inference failed: " + std::to_string(status));
        return makeResult(env, result);
    }

    std::vector<Detection> detections;
    int keypointOffset = 0;
    for (int i = 0; i < 3 && i < static_cast<int>(outputs.size()); ++i) {
        decodeHead(outputs[i], gState.outputs[i], gState.modelWidth, gState.modelHeight,
                   keypointOffset, detections);
        if (gState.outputs[i].n_dims >= 4) {
            keypointOffset += static_cast<int>(gState.outputs[i].dims[2] * gState.outputs[i].dims[3]);
        }
    }
    int keypointArea = totalKeypointArea(gState.outputs);
    const Detection* presenter = keypointArea > 0
            ? selectPresenter(detections, gState.modelWidth, gState.modelHeight,
                              outputs, gState.outputs)
            : nullptr;
    if (presenter != nullptr) {
        auto toSourceX = [&](float x) { return (x - static_cast<float>(xPad)) / letterboxScale; };
        auto toSourceY = [&](float y) { return (y - static_cast<float>(yPad)) / letterboxScale; };
        float sourceLeft = std::clamp(toSourceX(presenter->left), 0.0f, static_cast<float>(width));
        float sourceTop = std::clamp(toSourceY(presenter->top), 0.0f, static_cast<float>(height));
        float sourceRight = std::clamp(toSourceX(presenter->right), 0.0f, static_cast<float>(width));
        float sourceBottom = std::clamp(toSourceY(presenter->bottom), 0.0f, static_cast<float>(height));
        result[1] = presenter->score;
        result[2] = sourceLeft / static_cast<float>(width);
        result[3] = sourceTop / static_cast<float>(height);
        result[4] = sourceRight / static_cast<float>(width);
        result[5] = sourceBottom / static_cast<float>(height);
        if (presenter->keypointIndex >= 0 && presenter->keypointIndex < keypointArea) {
            for (int point = 0; point < kKeypointCount; ++point) {
                float x = keypointValue(*presenter, point, 0, outputs, gState.outputs,
                                        gState.modelWidth, gState.modelHeight);
                float y = keypointValue(*presenter, point, 1, outputs, gState.outputs,
                                        gState.modelWidth, gState.modelHeight);
                float confidence = keypointValue(*presenter, point, 2, outputs, gState.outputs,
                                                 gState.modelWidth, gState.modelHeight);
                int destination = 6 + point * 3;
                result[destination] = std::clamp(toSourceX(x) / static_cast<float>(width), 0.0f, 1.0f);
                result[destination + 1] = std::clamp(toSourceY(y) / static_cast<float>(height), 0.0f, 1.0f);
                result[destination + 2] = std::clamp(confidence, 0.0f, 1.0f);
            }
        }
    }
    auto end = std::chrono::steady_clock::now();
    result[0] = std::chrono::duration<float, std::milli>(end - start).count();
    rknn_outputs_release(gState.context, gState.io.n_output, outputs.data());
    return makeResult(env, result);
}

extern "C" JNIEXPORT void JNICALL
Java_io_github_technextcoder_gestureservice_RknnPoseNative_release(JNIEnv*, jclass) {
    std::lock_guard<std::mutex> lock(gMutex);
    releaseLocked();
}

extern "C" JNIEXPORT jstring JNICALL
Java_io_github_technextcoder_gestureservice_RknnPoseNative_lastError(JNIEnv* env, jclass) {
    std::lock_guard<std::mutex> lock(gMutex);
    return env->NewStringUTF(gState.error.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_io_github_technextcoder_gestureservice_RknnPoseNative_runtimeVersion(JNIEnv* env, jclass) {
    std::lock_guard<std::mutex> lock(gMutex);
    return env->NewStringUTF(gState.sdkVersion.c_str());
}
