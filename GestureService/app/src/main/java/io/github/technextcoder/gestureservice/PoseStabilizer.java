package io.github.technextcoder.gestureservice;

/** Visual-only temporal filtering for the selected presenter and body joints. */
public final class PoseStabilizer {
    private static final float BOX_ALPHA = 0.38f;
    private static final float JOINT_ALPHA = 0.46f;
    private static final float TARGET_SWITCH_IOU = 0.08f;

    private final float[] x = new float[PoseFrame.KEYPOINT_COUNT];
    private final float[] y = new float[PoseFrame.KEYPOINT_COUNT];
    private boolean ready;
    private float left;
    private float top;
    private float right;
    private float bottom;

    public synchronized PoseFrame stabilize(PoseFrame raw) {
        if (!raw.hasPerson()) {
            ready = false;
            return raw;
        }
        boolean switched = ready && iou(raw.left, raw.top, raw.right, raw.bottom,
                left, top, right, bottom) < TARGET_SWITCH_IOU;
        if (!ready || switched) {
            left = raw.left;
            top = raw.top;
            right = raw.right;
            bottom = raw.bottom;
            for (int i = 0; i < PoseFrame.KEYPOINT_COUNT; i++) {
                PoseFrame.Keypoint point = raw.keypoint(i);
                x[i] = point.x;
                y[i] = point.y;
            }
            ready = true;
        } else {
            left = lerp(left, raw.left, BOX_ALPHA);
            top = lerp(top, raw.top, BOX_ALPHA);
            right = lerp(right, raw.right, BOX_ALPHA);
            bottom = lerp(bottom, raw.bottom, BOX_ALPHA);
            for (int i = 0; i < PoseFrame.KEYPOINT_COUNT; i++) {
                PoseFrame.Keypoint point = raw.keypoint(i);
                if (point.confidence >= 0.20f) {
                    float alpha = (i == PoseFrame.LEFT_WRIST || i == PoseFrame.RIGHT_WRIST)
                            ? 0.52f : JOINT_ALPHA;
                    x[i] = lerp(x[i], point.x, alpha);
                    y[i] = lerp(y[i], point.y, alpha);
                }
            }
        }
        PoseFrame.Keypoint[] points = new PoseFrame.Keypoint[PoseFrame.KEYPOINT_COUNT];
        for (int i = 0; i < PoseFrame.KEYPOINT_COUNT; i++) {
            PoseFrame.Keypoint source = raw.keypoint(i);
            points[i] = new PoseFrame.Keypoint(x[i], y[i], source.confidence);
        }
        return new PoseFrame(raw.timestampMs, raw.inferenceMs, raw.personConfidence,
                left, top, right, bottom, points);
    }

    private float lerp(float from, float to, float alpha) {
        return from + alpha * (to - from);
    }

    private float iou(float aLeft, float aTop, float aRight, float aBottom,
                      float bLeft, float bTop, float bRight, float bBottom) {
        float intersectionWidth = Math.max(0f, Math.min(aRight, bRight) - Math.max(aLeft, bLeft));
        float intersectionHeight = Math.max(0f, Math.min(aBottom, bBottom) - Math.max(aTop, bTop));
        float intersection = intersectionWidth * intersectionHeight;
        float areaA = Math.max(0f, aRight - aLeft) * Math.max(0f, aBottom - aTop);
        float areaB = Math.max(0f, bRight - bLeft) * Math.max(0f, bBottom - bTop);
        float union = areaA + areaB - intersection;
        return union > 0f ? intersection / union : 0f;
    }
}
