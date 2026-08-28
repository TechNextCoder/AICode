package io.github.technextcoder.gestureservice;

import android.Manifest;
import android.app.Activity;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.SurfaceTexture;
import android.os.Build;
import android.os.Bundle;
import android.os.IBinder;
import android.provider.Settings;
import android.view.Gravity;
import android.view.Surface;
import android.view.TextureView;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.util.Locale;

public final class MainActivity extends Activity implements GestureCameraService.Listener {
    private static final int REQUEST_PERMISSIONS = 41;

    private TextureView preview;
    private PoseOverlayView overlay;
    private TextView serviceStatus;
    private TextView gestureStatus;
    private TextView metrics;
    private TextView directionStatus;
    private TextView eventCounters;
    private LinearLayout bottomPanel;
    private GestureCameraService service;
    private Surface previewSurface;
    private int previousCount;
    private int nextCount;

    private final ServiceConnection connection = new ServiceConnection() {
        @Override
        public void onServiceConnected(ComponentName name, IBinder binder) {
            service = ((GestureCameraService.LocalBinder) binder).service();
            service.addListener(MainActivity.this);
            attachPreviewIfReady();
        }

        @Override
        public void onServiceDisconnected(ComponentName name) {
            service = null;
            setStatus("手势服务已断开", true);
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        buildUi();
        hideSystemUi();
        if (hasRequiredPermissions()) {
            startAndBindService();
        } else {
            requestRequiredPermissions();
        }
    }

    @Override
    protected void onDestroy() {
        if (service != null) {
            service.removeListener(this);
            if (previewSurface != null) service.detachPreview(previewSurface);
        }
        try {
            unbindService(connection);
        } catch (IllegalArgumentException ignored) {
        }
        releasePreviewSurface();
        super.onDestroy();
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode != REQUEST_PERMISSIONS) return;
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startAndBindService();
        } else {
            setStatus("需要摄像头权限才能运行手势识别", true);
        }
    }

    @Override
    public void onPose(PoseFrame frame, GestureEngine.Snapshot gesture, float pipelineFps) {
        runOnUiThread(() -> {
            overlay.update(frame, gesture);
            gestureStatus.setText(String.format(Locale.CHINA,
                    "%s  ·  %s  ·  %.0f° → Δ%.0f°",
                    stateLabel(gesture.state), gesture.arm, gesture.angle, gesture.angleDrop));
            metrics.setText(String.format(Locale.CHINA,
                    "Native %.1f ms    Pipeline %.1f FPS    Person %.0f%%    Cooldown %d ms",
                    frame.inferenceMs, pipelineFps, frame.personConfidence * 100f, gesture.cooldownMs));
        });
    }

    @Override
    public void onGesture(GestureEngine.Event event, GestureEventDispatcher.Action action) {
        runOnUiThread(() -> {
            String direction = action == GestureEventDispatcher.Action.PREVIOUS
                    ? "向左挥 · 上一页"
                    : "向右挥 · 下一页";
            String detail = event == null
                    ? direction + " · 手动测试"
                    : String.format(Locale.CHINA, "%s · %.0f°→%.0f° / %dms",
                    direction, event.startAngle, event.endAngle, event.durationMs);
            directionStatus.setText(detail + " · BROADCAST");
            if (action == GestureEventDispatcher.Action.PREVIOUS) previousCount++; else nextCount++;
            updateCounters("已发送手势广播事件");
        });
    }

    @Override
    public void onServiceStatus(String status, boolean error) {
        runOnUiThread(() -> setStatus(status, error));
    }

    private void buildUi() {
        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(Color.BLACK);

        preview = new TextureView(this);
        preview.setScaleX(-1f);
        preview.setSurfaceTextureListener(new TextureView.SurfaceTextureListener() {
            @Override
            public void onSurfaceTextureAvailable(SurfaceTexture texture, int width, int height) {
                texture.setDefaultBufferSize(1280, 720);
                releasePreviewSurface();
                previewSurface = new Surface(texture);
                attachPreviewIfReady();
            }

            @Override
            public void onSurfaceTextureSizeChanged(SurfaceTexture texture, int width, int height) {}

            @Override
            public boolean onSurfaceTextureDestroyed(SurfaceTexture texture) {
                if (service != null && previewSurface != null) service.detachPreview(previewSurface);
                releasePreviewSurface();
                return true;
            }

            @Override
            public void onSurfaceTextureUpdated(SurfaceTexture texture) {}
        });
        root.addView(preview, match());

        overlay = new PoseOverlayView(this);
        overlay.setClickable(true);
        overlay.setContentDescription("显示或隐藏测试控制面板");
        overlay.setOnClickListener(v -> bottomPanel.setVisibility(
                bottomPanel.getVisibility() == View.VISIBLE ? View.GONE : View.VISIBLE));
        root.addView(overlay, match());

        LinearLayout topPanel = new LinearLayout(this);
        topPanel.setOrientation(LinearLayout.VERTICAL);
        topPanel.setPadding(dp(24), dp(18), dp(24), dp(18));
        topPanel.setBackgroundColor(Color.argb(190, 3, 14, 20));

        TextView title = text("GestureService · RKNN 隔空手势  ·  点击画面显示控制", 24, Color.WHITE);
        topPanel.addView(title);
        serviceStatus = text("正在启动…", 16, Color.rgb(0, 229, 255));
        topPanel.addView(serviceStatus);
        gestureStatus = text("等待人体姿态", 22, Color.rgb(190, 255, 0));
        topPanel.addView(gestureStatus);
        metrics = text("Native -- ms    Pipeline -- FPS", 15, Color.LTGRAY);
        topPanel.addView(metrics);

        FrameLayout.LayoutParams topParams = new FrameLayout.LayoutParams(dp(560), FrameLayout.LayoutParams.WRAP_CONTENT);
        topParams.gravity = Gravity.TOP | Gravity.LEFT;
        topParams.setMargins(dp(24), dp(24), 0, 0);
        root.addView(topPanel, topParams);

        bottomPanel = new LinearLayout(this);
        bottomPanel.setOrientation(LinearLayout.VERTICAL);
        bottomPanel.setPadding(dp(20), dp(14), dp(20), dp(14));
        bottomPanel.setBackgroundColor(Color.argb(160, 3, 14, 20));
        directionStatus = text("规则：向左挥＝上一页；向右挥＝下一页", 18, Color.WHITE);
        bottomPanel.addView(directionStatus);
        eventCounters = text("手势事件：PREVIOUS 0    NEXT 0", 16, Color.rgb(0, 229, 255));
        bottomPanel.addView(eventCounters);

        LinearLayout buttons = new LinearLayout(this);
        buttons.setOrientation(LinearLayout.HORIZONTAL);
        Button previous = button("测试上一页");
        previous.setOnClickListener(v -> {
            if (service != null) service.dispatchTestEvent(true);
        });
        Button next = button("测试下一页");
        next.setOnClickListener(v -> {
            if (service != null) service.dispatchTestEvent(false);
        });
        Button settings = button("应用设置");
        settings.setOnClickListener(v -> startActivity(new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS)
                .setData(android.net.Uri.parse("package:" + getPackageName()))));
        buttons.addView(previous);
        buttons.addView(next);
        buttons.addView(settings);
        bottomPanel.addView(buttons);

        FrameLayout.LayoutParams bottomParams = new FrameLayout.LayoutParams(dp(620), FrameLayout.LayoutParams.WRAP_CONTENT);
        bottomParams.gravity = Gravity.BOTTOM | Gravity.LEFT;
        bottomParams.setMargins(dp(24), 0, 0, dp(24));
        root.addView(bottomPanel, bottomParams);
        bottomPanel.setVisibility(View.GONE);

        setContentView(root);
    }

    private void startAndBindService() {
        Intent intent = new Intent(this, GestureCameraService.class);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) startForegroundService(intent); else startService(intent);
        bindService(intent, connection, Context.BIND_AUTO_CREATE);
    }

    private boolean hasRequiredPermissions() {
        return checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED;
    }

    private void requestRequiredPermissions() {
        if (Build.VERSION.SDK_INT >= 33) {
            requestPermissions(new String[]{Manifest.permission.CAMERA, Manifest.permission.POST_NOTIFICATIONS}, REQUEST_PERMISSIONS);
        } else {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, REQUEST_PERMISSIONS);
        }
    }

    private void attachPreviewIfReady() {
        if (service != null && previewSurface != null && previewSurface.isValid()) {
            service.attachPreview(previewSurface);
        }
    }

    private void releasePreviewSurface() {
        if (previewSurface != null) previewSurface.release();
        previewSurface = null;
    }

    private void setStatus(String status, boolean error) {
        serviceStatus.setText(status);
        serviceStatus.setTextColor(error ? Color.rgb(255, 100, 100) : Color.rgb(0, 229, 255));
    }

    private void updateCounters(String prefix) {
        eventCounters.setText(String.format(Locale.CHINA,
                "%s\n手势事件：PREVIOUS %d    NEXT %d", prefix, previousCount, nextCount));
    }

    private String stateLabel(GestureEngine.State state) {
        return switch (state) {
            case WAITING -> "等待举臂";
            case ARMED -> "已预备";
            case TRACKING -> "跟踪摆动";
            case COOLDOWN -> "冷却抑制";
        };
    }

    private void hideSystemUi() {
        if (Build.VERSION.SDK_INT >= 30) {
            getWindow().setDecorFitsSystemWindows(false);
            WindowInsetsController controller = getWindow().getInsetsController();
            if (controller != null) {
                controller.hide(WindowInsets.Type.statusBars() | WindowInsets.Type.navigationBars());
                controller.setSystemBarsBehavior(WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
            }
        } else {
            getWindow().getDecorView().setSystemUiVisibility(
                    View.SYSTEM_UI_FLAG_FULLSCREEN
                            | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                            | View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY);
        }
    }

    private TextView text(String value, int sp, int color) {
        TextView view = new TextView(this);
        view.setText(value);
        view.setTextSize(sp);
        view.setTextColor(color);
        view.setPadding(0, dp(4), 0, dp(4));
        return view;
    }

    private Button button(String label) {
        Button button = new Button(this);
        button.setText(label);
        button.setTextSize(15);
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(dp(180), dp(58));
        params.setMargins(0, dp(8), dp(12), 0);
        button.setLayoutParams(params);
        return button;
    }

    private FrameLayout.LayoutParams match() {
        return new FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT);
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }
}
