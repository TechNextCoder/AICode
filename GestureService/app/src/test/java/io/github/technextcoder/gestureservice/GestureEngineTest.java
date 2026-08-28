package io.github.technextcoder.gestureservice;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;

import org.junit.Test;

public final class GestureEngineTest {
    @Test
    public void userFacingLeftWaveMapsToPreviousPageDirection() {
        GestureEngine.Event event = runWave(true);
        assertEquals(GestureEngine.Direction.LEFT, event.direction);
    }

    @Test
    public void userFacingRightWaveMapsToNextPageDirection() {
        GestureEngine.Event event = runWave(false);
        assertEquals(GestureEngine.Direction.RIGHT, event.direction);
    }

    @Test
    public void cooldownSuppressesDuplicatePageTurn() {
        GestureEngine engine = new GestureEngine();
        assertNull(engine.onPose(frame(1000, true, 0.50f, 0.28f)));
        assertNull(engine.onPose(frame(1100, true, 0.57f, 0.38f)));
        assertNull(engine.onPose(frame(1200, true, 0.68f, 0.50f)));
        assertNotNull(engine.onPose(frame(1300, true, 0.78f, 0.54f)));
        assertNull(engine.onPose(frame(1400, true, 0.80f, 0.55f)));
        assertNull(engine.onPose(frame(1500, true, 0.82f, 0.55f)));
    }

    @Test
    public void smallHorizontalHandMotionDoesNotTurnPage() {
        GestureEngine engine = new GestureEngine();
        assertNull(engine.onPose(frame(1000, true, 0.50f, 0.28f)));
        assertNull(engine.onPose(frame(1100, true, 0.53f, 0.42f)));
        assertNull(engine.onPose(frame(1200, true, 0.56f, 0.54f)));
        assertNull(engine.onPose(frame(1300, true, 0.57f, 0.55f)));
        assertEquals(GestureEngine.State.TRACKING, engine.snapshot(1300).state);
    }

    private GestureEngine.Event runWave(boolean userFacingLeft) {
        GestureEngine engine = new GestureEngine();
        float sign = userFacingLeft ? 1f : -1f; // Camera X is opposite the mirrored/user-facing X.
        assertNull(engine.onPose(frame(1000, true, 0.50f, 0.28f)));
        assertNull(engine.onPose(frame(1100, true, 0.50f + sign * 0.07f, 0.38f)));
        assertNull(engine.onPose(frame(1200, true, 0.50f + sign * 0.18f, 0.50f)));
        GestureEngine.Event event = engine.onPose(frame(1300, true, 0.50f + sign * 0.28f, 0.54f));
        if (event == null) {
            event = engine.onPose(frame(1400, true, 0.50f + sign * 0.30f, 0.55f));
        }
        return event;
    }

    private PoseFrame frame(long timestamp, boolean leftArm, float wristX, float wristY) {
        PoseFrame.Keypoint[] points = new PoseFrame.Keypoint[PoseFrame.KEYPOINT_COUNT];
        for (int i = 0; i < points.length; i++) points[i] = new PoseFrame.Keypoint(0f, 0f, 0f);
        int shoulder = leftArm ? PoseFrame.LEFT_SHOULDER : PoseFrame.RIGHT_SHOULDER;
        int elbow = leftArm ? PoseFrame.LEFT_ELBOW : PoseFrame.RIGHT_ELBOW;
        int wrist = leftArm ? PoseFrame.LEFT_WRIST : PoseFrame.RIGHT_WRIST;
        points[shoulder] = new PoseFrame.Keypoint(0.50f, 0.72f, 0.95f);
        points[elbow] = new PoseFrame.Keypoint(0.50f, 0.55f, 0.95f);
        points[wrist] = new PoseFrame.Keypoint(wristX, wristY, 0.95f);
        return new PoseFrame(timestamp, 12f, 0.90f, 0.2f, 0.1f, 0.8f, 0.9f, points);
    }
}
