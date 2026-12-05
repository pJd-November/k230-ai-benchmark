# 板端模型适配器

每种任务或模型族在此实现输入绑定与后处理，避免把YOLO、分类和分割逻辑写进通用Runner。

首个适配器将在接入MobileNetV2时建立，接口至少包括：

- `load(model_path)`
- `preprocess(image)`
- `infer(input_tensor)`
- `postprocess(outputs)`
- `prediction_event(sample_id, result)`

