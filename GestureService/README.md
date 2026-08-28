# GestureService

面向 RK3588 Android 设备的本地隔空手势识别示例。应用使用 Camera2 采集画面，通过 RKNN Runtime 执行 YOLOv8n-Pose 推理，并依据肩、肘、腕轨迹识别左右挥动。

## 功能

- 前台 Service 持续采集摄像头并执行 NPU 推理
- Activity 展示相机预览、人体关键点和实时识别状态
- 根据前臂角度、位移、方向一致性和动作时长过滤误触
- 识别到挥动后发送普通 Android 广播事件
- 支持界面内手动触发上一页、下一页事件用于联调

## 手势规则

- 向左挥动：`PREVIOUS`
- 向右挥动：`NEXT`
- 起始前臂角度不低于 60°
- 角度下降不低于 35°，结束角度不高于 45°
- 有效动作时长为 100–650 ms
- 关键点置信度不低于 0.5
- 触发后冷却 800 ms

## 广播接口

识别结果通过普通广播发送，不需要系统权限：

```text
Action: io.github.technextcoder.gestureservice.GESTURE_EVENT
Extra action: PREVIOUS | NEXT
Extra eventTime: Unix timestamp in milliseconds
```

接收方可注册广播接收器，将事件映射到自己的演示或控制逻辑。公开版本不包含系统按键注入、root 命令或任何特权权限。

## 技术实现

- 输入：Camera2 `YUV_420_888`，1280×720
- 推理：RKNN Runtime，arm64-v8a
- 模型：YOLOv8n-Pose，RK3588 INT8，关键点输出保留高精度
- JNI：YUV 转 RGB、letterbox、RKNN 推理与姿态后处理
- 输出：17 个 COCO 关键点、人体框和置信度
- 多人场景：综合人体面积、中心位置、关键点质量和连续跟踪选择主讲人

## 构建

准备 JDK 17 或更高版本以及 Android SDK。从仓库根目录进入项目后执行：

```bash
cd GestureService
./gradlew testDebugUnitTest assembleDebug
```

调试 APK 输出到：

```text
app/build/outputs/apk/debug/app-debug.apk
```

## 模型转换

`tools/convert_yolov8_pose.py` 提供模型转换入口，`tools/export_raw_keypoint_outputs.py` 与 `tools/validate_raw_keypoint_outputs.py` 用于导出和验证关键点输出。转换环境需要安装与目标设备兼容的 RKNN Toolkit2。

## 隐私与发布说明

- 摄像头帧只在设备本地参与推理，不上传到网络
- 仓库不包含签名材料、密钥库、证书、私钥或本机 SDK 路径
- 包名为通用的 `io.github.technextcoder.gestureservice`
- 模型、RKNN Runtime 和头文件不属于本项目原创内容，使用及再分发需遵守各自上游许可
- 第三方组件来源、校验值和许可边界见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
