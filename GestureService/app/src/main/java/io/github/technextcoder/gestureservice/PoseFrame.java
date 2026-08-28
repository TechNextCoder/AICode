package io.github.technextcoder.gestureservice;

import java.util.Arrays;

public final class PoseFrame {
    public static final int KEYPOINT_COUNT = 17;
    public static final int LEFT_SHOULDER = 5;
    public static final int RIGHT_SHOULDER = 6;
    public static final int LEFT_ELBOW = 7;
    public static final int RIGHT_ELBOW = 8;
    public static final int LEFT_WRIST = 9;
    public static final int RIGHT_WRIST = 10;

    public static final class Keypoint {
        public final float x;
        public final float y;
        public final float confidence;

        public Keypoint(float x, float y, float confidence) {
            this.x = x;
            this.y = y;
            this.confidence = confidence;
        }
    }

    public final long timestampMs;
    public final float inferenceMs;
    public final float personConfidence;
    public final float left;
    public final float top;
    public final float right;
    public final float bottom;
    private final Keypoint[] keypoints;

    public PoseFrame(long timestampMs, float inferenceMs, float personConfidence,
                     float left, float top, float right, float bottom, Keypoint[] keypoints) {
        this.timestampMs = timestampMs;
        this.inferenceMs = inferenceMs;
        this.personConfidence = personConfidence;
        this.left = left;
        this.top = top;
        this.right = right;
        this.bottom = bottom;
        this.keypoints = Arrays.copyOf(keypoints, keypoints.length);
    }

    public Keypoint keypoint(int index) {
        return keypoints[index];
    }

    public boolean hasPerson() {
        return personConfidence > 0f && keypoints.length == KEYPOINT_COUNT;
    }

    public static PoseFrame fromNative(long timestampMs, float[] values) {
        if (values == null || values.length < 57 || values[1] <= 0f) {
            return empty(timestampMs, values != null && values.length > 0 ? Math.abs(values[0]) : 0f);
        }
        Keypoint[] points = new Keypoint[KEYPOINT_COUNT];
        int offset = 6;
        for (int i = 0; i < KEYPOINT_COUNT; i++) {
            points[i] = new Keypoint(values[offset], values[offset + 1], values[offset + 2]);
            offset += 3;
        }
        return new PoseFrame(timestampMs, values[0], values[1], values[2], values[3], values[4], values[5], points);
    }

    public static PoseFrame empty(long timestampMs, float inferenceMs) {
        Keypoint[] points = new Keypoint[KEYPOINT_COUNT];
        for (int i = 0; i < KEYPOINT_COUNT; i++) {
            points[i] = new Keypoint(0f, 0f, 0f);
        }
        return new PoseFrame(timestampMs, inferenceMs, 0f, 0f, 0f, 0f, 0f, points);
    }
}
