# LTDNet AI-TODv2 Demo

这个 demo 包含：

- `ltdnet_aitodv2_demo.html`：前端页面，支持上传图片、选择方案、展示检测框。
- `ltdnet_demo_server.py`：后端接口，调用 LTDNet 配置和 checkpoint 真实推理。
- `requirements_demo.txt`：后端接口额外依赖。

## 1. 安装依赖

在已经能训练/测试 LTDNet 的环境里执行：

```bash
cd LTDNet
pip install -r demo/requirements_demo.txt
```

## 2. 启动后端

原始模型示例：

```bash
python demo/ltdnet_demo_server.py \
  --config configs_ltdnet/ltdnet/LTDNet_AI_TODv2.py \
  --checkpoint work_dirs/LTDNet_AI_TODv2/latest.pth \
  --device cuda:0 \
  --host 0.0.0.0 \
  --port 8000
```

小目标增强模型示例：

```bash
python demo/ltdnet_demo_server.py \
  --config configs_ltdnet/ltdnet/LTDNet_AI_TODv2_acc_smallobj_head.py \
  --checkpoint work_dirs/LTDNet_AI_TODv2_acc_smallobj_head/latest.pth \
  --device cuda:0 \
  --host 0.0.0.0 \
  --port 8000
```

把 `--checkpoint` 改成你服务器实际存在的权重路径，比如 `epoch_36.pth`。

## 3. 打开前端

浏览器打开：

```text
demo/ltdnet_aitodv2_demo.html
```

如果浏览器和后端在同一台机器：

```text
http://127.0.0.1:8000/predict
```

如果浏览器在你本地电脑、后端在服务器，把页面里的接口改成：

```text
http://服务器IP:8000/predict
```

然后勾选“使用后端模型接口”，上传图片并点击“开始测试”。

## 4. 接口格式

前端向 `/predict` 发送 `multipart/form-data`：

- `image`：上传图片
- `model`：页面选择的方案名
- `score_thr`：置信度阈值

后端返回：

```json
{
  "boxes": [
    {
      "x1": 120.0,
      "y1": 80.0,
      "x2": 145.0,
      "y2": 104.0,
      "score": 0.91,
      "label": "airplane"
    }
  ],
  "image": {
    "width": 800,
    "height": 800
  },
  "model": "small"
}
```

## 5. 常见问题

如果页面提示接口失败：

- 先访问 `http://服务器IP:8000/health`，确认后端启动。
- 检查 checkpoint 路径是否存在。
- 检查服务器防火墙或端口是否开放。
- 如果显卡不可用，把 `--device cuda:0` 改成 `--device cpu`，但推理会慢很多。
