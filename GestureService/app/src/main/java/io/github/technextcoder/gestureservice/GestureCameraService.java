package io.github.technextcoder.gestureservice;

import android.Manifest;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.ImageFormat;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.media.Image;
import android.media.ImageReader;
import android.os.Binder;
import android.os.Build;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.IBinder;
import android.os.SystemClock;
import android.util.Log;
import android.view.Surface;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CopyOnWriteArraySet;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

public final class GestureCameraService extends Service {
    public interface Listener {
        void onPose(PoseFrame frame, GestureEngine.Snapshot gesture, float pipelineFps);
        void onGesture(GestureEngine.Event event, GestureEventDispatcher.Action action);
        void onServiceStatus(String status, boolean error);
    }

    public final class LocalBinder extends Binder {
        public GestureCameraService service() {
            return GestureCameraService.this;
        }
    }

    private static final String TAG = "GestureService";
    private static final String CHANNEL_ID = "gesture_service_camera";
    private static final int NOTIFICATION_ID = 1001;
    private static final int CAMERA_WIDTH = 1280;
    private static final int CAMERA_HEIGHT = 720;
    private static final String MODEL_ASSET = "yolov8n-pose-rk3588-int8-raw-kpt.rknn";

    private final LocalBinder binder = new LocalBinder();
    private final Set<Listener> listeners = new CopyOnWriteArraySet<>();
    private final GestureEngine gestureEngine = new GestureEngine();
    private final PoseStabilizer poseStabilizer = new PoseStabilizer();
    private final AtomicBoolean inferenceBusy = new AtomicBoolean(false);
    private final ExecutorService inferenceExecutor = Executors.newSingleThreadExecutor(r -> new Thread(r, "gesture-npu"));
    private final ExecutorService eventExecutor = Executors.newSingleThreadExecutor(r -> new Thread(r, "gesture-event"));

    private HandlerThread cameraThread;
    private Handler cameraHandler;
    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private int captureSessionGeneration;
    private ImageReader imageReader;
    private Surface previewSurface;
    private volatile boolean modelReady;
    private float pipelineFps;
    private long lastFrameMs;

    @Override
    public void onCreate() {
        super.onCreate();
        createNotificationChannel();
        startForeground(NOTIFICATION_ID, buildNotification());
        cameraThread = new HandlerThread("gesture-camera");
        cameraThread.start();
        cameraHandler = new Handler(cameraThread.getLooper());
        initializeModel();
        cameraHandler.post(this::openCamera);
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null && "stop".equals(intent.getAction())) {
            stopSelf();
            return START_NOT_STICKY;
        }
        return START_STICKY;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return binder;
    }

    public void addListener(Listener listener) {
        listeners.add(listener);
        listener.onServiceStatus(modelReady ? "RKNN模型已加载" : "正在加载RKNN模型", false);
    }

    public void removeListener(Listener listener) {
        listeners.remove(listener);
    }

    public void attachPreview(Surface surface) {
        cameraHandler.post(() -> {
            previewSurface = surface;
            createCaptureSession();
        });
    }

    public void detachPreview(Surface surface) {
        cameraHandler.post(() -> {
            if (previewSurface == surface) {
                previewSurface = null;
                createCaptureSession();
            }
        });
    }

    public void dispatchTestEvent(boolean previous) {
        dispatchEvent(previous
                ? GestureEventDispatcher.Action.PREVIOUS
                : GestureEventDispatcher.Action.NEXT, null);
    }

    @Override
    public void onDestroy() {
        closeCamera();
        inferenceExecutor.execute(RknnPoseNative::release);
        inferenceExecutor.shutdown();
        eventExecutor.shutdown();
        if (cameraThread != null) cameraThread.quitSafely();
        super.onDestroy();
    }

    private void initializeModel() {
        inferenceExecutor.execute(() -> {
            try {
                File model = copyAssetToFiles(MODEL_ASSET);
                int result = RknnPoseNative.init(model.getAbsolutePath());
                modelReady = result == 0;
                if (modelReady) {
                    notifyStatus("RKNN就绪 · " + RknnPoseNative.runtimeVersion(), false);
                } else {
                    notifyStatus("RKNN加载失败 · " + RknnPoseNative.lastError(), true);
                }
            } catch (Throwable error) {
                Log.e(TAG, "model initialization failed", error);
                notifyStatus("模型初始化失败 · " + error.getMessage(), true);
            }
        });
    }

    private File copyAssetToFiles(String name) throws IOException {
        File modelDir = new File(getFilesDir(), "models");
        if (!modelDir.exists() && !modelDir.mkdirs()) {
            throw new IOException("无法创建模型目录");
        }
        File target = new File(modelDir, name);
        if (target.exists() && target.length() > 1024 * 1024) return target;
        try (InputStream input = getAssets().open(name);
             OutputStream output = new FileOutputStream(target)) {
            byte[] buffer = new byte[64 * 1024];
            int read;
            while ((read = input.read(buffer)) >= 0) output.write(buffer, 0, read);
        }
        return target;
    }

    private void openCamera() {
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            notifyStatus("缺少摄像头权限", true);
            return;
        }
        try {
            CameraManager manager = (CameraManager) getSystemService(Context.CAMERA_SERVICE);
            String cameraId = findFrontCamera(manager);
            if (cameraId == null) {
                notifyStatus("未找到可用摄像头", true);
                return;
            }
            imageReader = ImageReader.newInstance(CAMERA_WIDTH, CAMERA_HEIGHT, ImageFormat.YUV_420_888, 3);
            imageReader.setOnImageAvailableListener(this::onImageAvailable, cameraHandler);
            manager.openCamera(cameraId, new CameraDevice.StateCallback() {
                @Override
                public void onOpened(CameraDevice camera) {
                    cameraDevice = camera;
                    notifyStatus("摄像头已连接 · " + CAMERA_WIDTH + "×" + CAMERA_HEIGHT, false);
                    createCaptureSession();
                }

                @Override
                public void onDisconnected(CameraDevice camera) {
                    camera.close();
                    cameraDevice = null;
                    notifyStatus("摄像头已断开", true);
                }

                @Override
                public void onError(CameraDevice camera, int error) {
                    camera.close();
                    cameraDevice = null;
                    notifyStatus("摄像头错误 · " + error, true);
                }
            }, cameraHandler);
        } catch (CameraAccessException | SecurityException error) {
            Log.e(TAG, "open camera failed", error);
            notifyStatus("打开摄像头失败 · " + error.getMessage(), true);
        }
    }

    private String findFrontCamera(CameraManager manager) throws CameraAccessException {
        String fallback = null;
        for (String id : manager.getCameraIdList()) {
            if (fallback == null) fallback = id;
            CameraCharacteristics characteristics = manager.getCameraCharacteristics(id);
            Integer facing = characteristics.get(CameraCharacteristics.LENS_FACING);
            if (facing != null && facing == CameraCharacteristics.LENS_FACING_FRONT) return id;
        }
        return fallback;
    }

    private void createCaptureSession() {
        if (cameraDevice == null || imageReader == null) return;
        try {
            final int generation = ++captureSessionGeneration;
            if (captureSession != null) {
                captureSession.close();
                captureSession = null;
            }
            List<Surface> outputs = new ArrayList<>();
            outputs.add(imageReader.getSurface());
            final Surface activePreview = previewSurface != null && previewSurface.isValid() ? previewSurface : null;
            if (activePreview != null) outputs.add(activePreview);
            cameraDevice.createCaptureSession(outputs, new CameraCaptureSession.StateCallback() {
                @Override
                public void onConfigured(CameraCaptureSession session) {
                    if (cameraDevice == null || generation != captureSessionGeneration) {
                        session.close();
                        return;
                    }
                    captureSession = session;
                    try {
                        CaptureRequest.Builder request = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
                        request.addTarget(imageReader.getSurface());
                        if (activePreview != null && activePreview.isValid()) request.addTarget(activePreview);
                        request.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO);
                        request.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);
                        session.setRepeatingRequest(request.build(), null, cameraHandler);
                    } catch (CameraAccessException | IllegalStateException error) {
                        notifyStatus("启动相机数据流失败 · " + error.getMessage(), true);
                    }
                }

                @Override
                public void onConfigureFailed(CameraCaptureSession session) {
                    notifyStatus("相机输出配置失败", true);
                }
            }, cameraHandler);
        } catch (CameraAccessException | IllegalArgumentException error) {
            Log.e(TAG, "create capture session failed", error);
            notifyStatus("创建相机数据流失败 · " + error.getMessage(), true);
        }
    }

    private void onImageAvailable(ImageReader reader) {
        Image image = reader.acquireLatestImage();
        if (image == null) return;
        if (!modelReady || !inferenceBusy.compareAndSet(false, true)) {
            image.close();
            return;
        }
        inferenceExecutor.execute(() -> processImage(image));
    }

    private void processImage(Image image) {
        try {
            Image.Plane[] planes = image.getPlanes();
            // Slice keeps JNI's direct-buffer address aligned with each plane's current position.
            ByteBuffer y = planes[0].getBuffer().slice();
            ByteBuffer u = planes[1].getBuffer().slice();
            ByteBuffer v = planes[2].getBuffer().slice();
            float[] nativeResult = RknnPoseNative.infer(
                    y, u, v, image.getWidth(), image.getHeight(),
                    planes[0].getRowStride(),
                    planes[1].getRowStride(), planes[1].getPixelStride(),
                    planes[2].getRowStride(), planes[2].getPixelStride());
            long now = SystemClock.elapsedRealtime();
            PoseFrame rawFrame = PoseFrame.fromNative(now, nativeResult);
            PoseFrame frame = poseStabilizer.stabilize(rawFrame);
            updateFps(now);
            GestureEngine.Event event = gestureEngine.onPose(rawFrame);
            GestureEngine.Snapshot snapshot = gestureEngine.snapshot(now);
            for (Listener listener : listeners) listener.onPose(frame, snapshot, pipelineFps);
            if (event != null) {
                GestureEventDispatcher.Action action = event.direction == GestureEngine.Direction.LEFT
                        ? GestureEventDispatcher.Action.PREVIOUS
                        : GestureEventDispatcher.Action.NEXT;
                dispatchEvent(action, event);
            }
        } catch (Throwable error) {
            Log.e(TAG, "pose inference failed", error);
            notifyStatus("推理失败 · " + error.getMessage(), true);
        } finally {
            image.close();
            inferenceBusy.set(false);
        }
    }

    private void updateFps(long now) {
        if (lastFrameMs > 0 && now > lastFrameMs) {
            float instant = 1000f / (now - lastFrameMs);
            pipelineFps = pipelineFps == 0f ? instant : pipelineFps * 0.82f + instant * 0.18f;
        }
        lastFrameMs = now;
    }

    private void dispatchEvent(GestureEventDispatcher.Action action, GestureEngine.Event event) {
        eventExecutor.execute(() -> {
            GestureEventDispatcher.dispatch(this, action);
            for (Listener listener : listeners) listener.onGesture(event, action);
        });
    }

    private void closeCamera() {
        captureSessionGeneration++;
        if (captureSession != null) captureSession.close();
        captureSession = null;
        if (cameraDevice != null) cameraDevice.close();
        cameraDevice = null;
        if (imageReader != null) imageReader.close();
        imageReader = null;
    }

    private void notifyStatus(String status, boolean error) {
        Log.i(TAG, status);
        for (Listener listener : listeners) listener.onServiceStatus(status, error);
    }

    private void createNotificationChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return;
        NotificationChannel channel = new NotificationChannel(
                CHANNEL_ID,
                getString(R.string.service_channel),
                NotificationManager.IMPORTANCE_LOW);
        channel.setDescription(getString(R.string.service_notification));
        getSystemService(NotificationManager.class).createNotificationChannel(channel);
    }

    private Notification buildNotification() {
        Intent open = new Intent(this, MainActivity.class);
        PendingIntent pendingIntent = PendingIntent.getActivity(
                this, 0, open, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        Notification.Builder builder = Build.VERSION.SDK_INT >= Build.VERSION_CODES.O
                ? new Notification.Builder(this, CHANNEL_ID)
                : new Notification.Builder(this);
        return builder
                .setSmallIcon(android.R.drawable.ic_menu_camera)
                .setContentTitle(getString(R.string.app_name))
                .setContentText(getString(R.string.service_notification))
                .setContentIntent(pendingIntent)
                .setOngoing(true)
                .build();
    }
}
