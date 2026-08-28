# Third-party notices

本文件记录仓库内第三方组件的来源与许可边界，不替代相应权利人的正式许可文本，也不授予任何额外权利。

## RKNN SDK components

以下文件属于 RKNN SDK 相关组件，并非本项目原创代码：

- `app/src/main/cpp/include/rknn_api.h`
  - SHA-256：`84e78272b39e58f7ebf188798645854ebd359095001c6b4188705abb97b19482`
- `app/src/main/jniLibs/arm64-v8a/librknnrt.so`
  - SHA-256：`10cc1c06910e0dfc252724e7ae4fe8aaad60bd7d288f6375143fc2f600506734`

参考来源：

- RKNN Toolkit2：<https://github.com/airockchip/rknn-toolkit2>
- RKNN SDK License：<https://github.com/airockchip/rknn-toolkit2/blob/master/LICENSE>
- RKNN Model Zoo：<https://github.com/airockchip/rknn_model_zoo>

文件中的原始版权和限制性声明必须保留。使用者应在下载、使用或再分发前自行确认已接受并满足 RKNN SDK License。

## YOLOv8n-Pose RKNN model

包含的模型文件：

- `app/src/main/assets/yolov8n-pose-rk3588-int8-raw-kpt.rknn`
  - SHA-256：`7595214872fe57f0f8db20d706e0ac54a1b64e5c648d914bdf428c21541030cf`
  - 格式：RKNN，目标平台 RK3588
  - 转换器版本：RKNN Toolkit2 2.3.0

该文件由 YOLOv8n-Pose 模型转换而来。Ultralytics 对其代码和模型提供 AGPL-3.0 与商业授权两种许可路径：

- Ultralytics 项目：<https://github.com/ultralytics/ultralytics>
- Ultralytics 许可说明：<https://docs.ultralytics.com/help/license/>

在公开分发该模型及其集成应用前，发布者必须确认所采用的原始权重来源，并选择满足条件的 AGPL-3.0 或商业许可路径。

## Project licensing status

本项目当前尚未声明统一的软件许可证。公开可见不等于授予复制、修改、分发或商业使用权；在发布者确定项目许可证前，保留所有未明确授予的权利。
