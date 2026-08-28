package io.github.technextcoder.gestureservice;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.util.AttributeSet;
import android.view.View;

public final class PoseOverlayView extends View {
    private static final int[][] BONES = {
            {5, 6}, {5, 7}, {7, 9}, {6, 8}, {8, 10},
            {5, 11}, {6, 12}, {11, 12}, {11, 13}, {13, 15}, {12, 14}, {14, 16}
    };

    private final Paint bonePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint activePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint jointPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint wristPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint boxPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private volatile PoseFrame frame = PoseFrame.empty(0L, 0f);
    private volatile GestureEngine.Snapshot gesture;

    public PoseOverlayView(Context context) {
        this(context, null);
    }

    public PoseOverlayView(Context context, AttributeSet attrs) {
        super(context, attrs);
        bonePaint.setColor(Color.rgb(0, 229, 255));
        bonePaint.setStrokeWidth(dp(3));
        bonePaint.setStyle(Paint.Style.STROKE);
        activePaint.setColor(Color.rgb(190, 255, 0));
        activePaint.setStrokeWidth(dp(6));
        activePaint.setStyle(Paint.Style.STROKE);
        jointPaint.setColor(Color.WHITE);
        jointPaint.setStyle(Paint.Style.FILL);
        wristPaint.setColor(Color.rgb(255, 82, 150));
        wristPaint.setStrokeWidth(dp(4));
        wristPaint.setStyle(Paint.Style.STROKE);
        boxPaint.setColor(Color.argb(180, 0, 229, 255));
        boxPaint.setStrokeWidth(dp(2));
        boxPaint.setStyle(Paint.Style.STROKE);
    }

    public void update(PoseFrame frame, GestureEngine.Snapshot gesture) {
        this.frame = frame;
        this.gesture = gesture;
        postInvalidateOnAnimation();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        PoseFrame current = frame;
        if (!current.hasPerson()) return;

        RectF box = new RectF(
                mapX(current.right), mapY(current.top),
                mapX(current.left), mapY(current.bottom));
        canvas.drawRect(box, boxPaint);

        for (int[] bone : BONES) {
            PoseFrame.Keypoint from = current.keypoint(bone[0]);
            PoseFrame.Keypoint to = current.keypoint(bone[1]);
            if (from.confidence < 0.35f || to.confidence < 0.35f) continue;
            Paint paint = isActiveArmBone(bone) ? activePaint : bonePaint;
            canvas.drawLine(mapX(from.x), mapY(from.y), mapX(to.x), mapY(to.y), paint);
        }

        for (int i = 0; i < PoseFrame.KEYPOINT_COUNT; i++) {
            PoseFrame.Keypoint point = current.keypoint(i);
            if (point.confidence >= 0.35f) {
                canvas.drawCircle(mapX(point.x), mapY(point.y), dp(i >= 5 && i <= 10 ? 6 : 4), jointPaint);
            }
        }
        drawWristTarget(canvas, current, PoseFrame.LEFT_WRIST);
        drawWristTarget(canvas, current, PoseFrame.RIGHT_WRIST);
    }

    private void drawWristTarget(Canvas canvas, PoseFrame current, int index) {
        PoseFrame.Keypoint wrist = current.keypoint(index);
        if (wrist.confidence < 0.45f) return;
        float centerX = mapX(wrist.x);
        float centerY = mapY(wrist.y);
        canvas.drawCircle(centerX, centerY, dp(12), wristPaint);
        canvas.drawLine(centerX - dp(15), centerY, centerX + dp(15), centerY, wristPaint);
        canvas.drawLine(centerX, centerY - dp(15), centerX, centerY + dp(15), wristPaint);
    }

    private boolean isActiveArmBone(int[] bone) {
        GestureEngine.Snapshot snapshot = gesture;
        if (snapshot == null) return false;
        if ("左臂".equals(snapshot.arm)) {
            return (bone[0] == 5 && bone[1] == 7) || (bone[0] == 7 && bone[1] == 9);
        }
        if ("右臂".equals(snapshot.arm)) {
            return (bone[0] == 6 && bone[1] == 8) || (bone[0] == 8 && bone[1] == 10);
        }
        return false;
    }

    private float mapX(float normalizedCameraX) {
        // This camera HAL already exposes ImageReader coordinates in the same
        // visual orientation as the mirrored preview. Mirroring here again moves
        // the pose to the opposite side of the screen.
        return normalizedCameraX * getWidth();
    }

    private float mapY(float normalizedY) {
        return normalizedY * getHeight();
    }

    private float dp(float value) {
        return value * getResources().getDisplayMetrics().density;
    }
}
