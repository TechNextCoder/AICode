package io.github.technextcoder.gestureservice;

import java.nio.ByteBuffer;

public final class RknnPoseNative {
    static {
        System.loadLibrary("gesture_pose");
    }

    private RknnPoseNative() {}

    public static native int init(String modelPath);

    public static native float[] infer(
            ByteBuffer y,
            ByteBuffer u,
            ByteBuffer v,
            int width,
            int height,
            int yRowStride,
            int uRowStride,
            int uPixelStride,
            int vRowStride,
            int vPixelStride);

    public static native void release();

    public static native String lastError();

    public static native String runtimeVersion();
}
