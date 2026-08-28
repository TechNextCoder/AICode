package io.github.technextcoder.gestureservice;

import java.util.ArrayDeque;
import java.util.Deque;

public final class GestureEngine {
    public enum State { WAITING, ARMED, TRACKING, COOLDOWN }
    public enum Direction { LEFT, RIGHT }

    public static final class Event {
        public final Direction direction;
        public final float startAngle;
        public final float endAngle;
        public final long durationMs;

        Event(Direction direction, float startAngle, float endAngle, long durationMs) {
            this.direction = direction;
            this.startAngle = startAngle;
            this.endAngle = endAngle;
            this.durationMs = durationMs;
        }
    }

    public static final class Snapshot {
        public final State state;
        public final String arm;
        public final float angle;
        public final float angleDrop;
        public final long cooldownMs;

        Snapshot(State state, String arm, float angle, float angleDrop, long cooldownMs) {
            this.state = state;
            this.arm = arm;
            this.angle = angle;
            this.angleDrop = angleDrop;
            this.cooldownMs = cooldownMs;
        }
    }

    // The INT8 model's wrist score commonly sits around 0.4 even when its
    // location is visually correct. Presenter selection already requires a
    // visible head, shoulders and a complete arm, so 0.38 is still guarded
    // against isolated false wrist points while allowing a real raised arm.
    private static final float KEYPOINT_CONFIDENCE = 0.38f;
    private static final float START_ANGLE = 60f;
    private static final float END_ANGLE = 45f;
    private static final float ANGLE_DROP = 35f;
    private static final float MIN_HORIZONTAL_TRAVEL = 0.10f;
    private static final long MIN_DURATION_MS = 100L;
    private static final long MAX_DURATION_MS = 650L;
    private static final long COOLDOWN_MS = 800L;
    private static final float EMA_ALPHA = 0.42f;

    private final float[] smoothX = new float[PoseFrame.KEYPOINT_COUNT];
    private final float[] smoothY = new float[PoseFrame.KEYPOINT_COUNT];
    private final boolean[] smoothReady = new boolean[PoseFrame.KEYPOINT_COUNT];
    private final Deque<Integer> directionSigns = new ArrayDeque<>();

    private State state = State.WAITING;
    private String activeArm = "--";
    private float peakAngle;
    private float peakWristX;
    private float currentAngle;
    private long peakTimeMs;
    private long cooldownUntilMs;
    private long lastPoseMs;

    public synchronized Event onPose(PoseFrame frame) {
        long now = frame.timestampMs;
        if (state == State.COOLDOWN) {
            if (now < cooldownUntilMs) {
                return null;
            }
            resetTracking(false);
        }

        if (!frame.hasPerson()) {
            if (lastPoseMs > 0 && now - lastPoseMs > 250L) {
                resetTracking(true);
            }
            return null;
        }
        lastPoseMs = now;
        updateSmoothing(frame);

        Arm left = arm(frame, true);
        Arm right = arm(frame, false);
        Arm selected = choose(left, right);
        if (selected == null) {
            if (state != State.WAITING && now - peakTimeMs > 250L) {
                resetTracking(false);
            }
            return null;
        }

        if (!activeArm.equals("--") && !activeArm.equals(selected.name)) {
            resetTracking(false);
        }
        activeArm = selected.name;
        currentAngle = selected.angle;

        if (state == State.WAITING) {
            if (currentAngle >= START_ANGLE) {
                state = State.ARMED;
                peakAngle = currentAngle;
                peakWristX = selected.wristX;
                peakTimeMs = now;
                directionSigns.clear();
            }
            return null;
        }

        if (currentAngle > peakAngle) {
            peakAngle = currentAngle;
            peakWristX = selected.wristX;
            peakTimeMs = now;
            directionSigns.clear();
        }

        long duration = now - peakTimeMs;
        if (duration > MAX_DURATION_MS) {
            resetTracking(false);
            return null;
        }

        if (currentAngle < peakAngle - 4f) {
            state = State.TRACKING;
        }

        if (Math.abs(selected.horizontal) >= 0.03f) {
            directionSigns.addLast(selected.horizontal < 0f ? -1 : 1);
            while (directionSigns.size() > 5) {
                directionSigns.removeFirst();
            }
        }

        float drop = peakAngle - currentAngle;
        if (state == State.TRACKING
                && duration >= MIN_DURATION_MS
                && drop >= ANGLE_DROP
                && currentAngle <= END_ANGLE
                && Math.abs(selected.wristX - peakWristX) >= MIN_HORIZONTAL_TRAVEL
                && directionStable()) {
            int sign = directionSigns.peekLast();
            Direction direction = sign < 0 ? Direction.LEFT : Direction.RIGHT;
            Event event = new Event(direction, peakAngle, currentAngle, duration);
            state = State.COOLDOWN;
            cooldownUntilMs = now + COOLDOWN_MS;
            directionSigns.clear();
            return event;
        }
        return null;
    }

    public synchronized Snapshot snapshot(long nowMs) {
        return new Snapshot(
                state,
                activeArm,
                currentAngle,
                Math.max(0f, peakAngle - currentAngle),
                Math.max(0L, cooldownUntilMs - nowMs));
    }

    private void updateSmoothing(PoseFrame frame) {
        for (int i = 0; i < PoseFrame.KEYPOINT_COUNT; i++) {
            PoseFrame.Keypoint point = frame.keypoint(i);
            if (point.confidence < 0.05f) continue;
            if (!smoothReady[i]) {
                smoothX[i] = point.x;
                smoothY[i] = point.y;
                smoothReady[i] = true;
            } else {
                smoothX[i] += EMA_ALPHA * (point.x - smoothX[i]);
                smoothY[i] += EMA_ALPHA * (point.y - smoothY[i]);
            }
        }
    }

    private Arm arm(PoseFrame frame, boolean left) {
        int shoulderIndex = left ? PoseFrame.LEFT_SHOULDER : PoseFrame.RIGHT_SHOULDER;
        int elbowIndex = left ? PoseFrame.LEFT_ELBOW : PoseFrame.RIGHT_ELBOW;
        int wristIndex = left ? PoseFrame.LEFT_WRIST : PoseFrame.RIGHT_WRIST;
        PoseFrame.Keypoint shoulder = frame.keypoint(shoulderIndex);
        PoseFrame.Keypoint elbow = frame.keypoint(elbowIndex);
        PoseFrame.Keypoint wrist = frame.keypoint(wristIndex);
        float confidence = Math.min(shoulder.confidence, Math.min(elbow.confidence, wrist.confidence));
        if (confidence < KEYPOINT_CONFIDENCE || !smoothReady[elbowIndex] || !smoothReady[wristIndex]) {
            return null;
        }
        if (smoothY[wristIndex] > smoothY[elbowIndex] + 0.14f) {
            return null;
        }

        // The preview is mirrored for the presenter, so convert camera X into screen/user X here.
        float elbowX = 1f - smoothX[elbowIndex];
        float wristX = 1f - smoothX[wristIndex];
        float dy = Math.abs(smoothY[wristIndex] - smoothY[elbowIndex]);
        float dx = Math.abs(wristX - elbowX);
        float angle = (float) Math.toDegrees(Math.atan2(dy, dx + 1e-4f));
        return new Arm(left ? "左臂" : "右臂", angle, wristX - elbowX, wristX, confidence);
    }

    private Arm choose(Arm left, Arm right) {
        if (left == null) return right;
        if (right == null) return left;
        if (left.name.equals(activeArm)) return left;
        if (right.name.equals(activeArm)) return right;
        return left.confidence >= right.confidence ? left : right;
    }

    private boolean directionStable() {
        if (directionSigns.size() < 2) return false;
        int expected = directionSigns.peekLast();
        int matches = 0;
        for (int sign : directionSigns) {
            if (sign == expected) matches++;
        }
        return matches >= Math.max(2, (int) Math.ceil(directionSigns.size() * 0.75));
    }

    private void resetTracking(boolean clearSmoothing) {
        state = State.WAITING;
        activeArm = "--";
        peakAngle = 0f;
        peakWristX = 0f;
        currentAngle = 0f;
        peakTimeMs = 0L;
        directionSigns.clear();
        if (clearSmoothing) {
            for (int i = 0; i < smoothReady.length; i++) smoothReady[i] = false;
        }
    }

    private record Arm(String name, float angle, float horizontal, float wristX, float confidence) {}
}
