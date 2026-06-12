"""HTTP inference server for the LTDNet AI-TODv2 web demo.

Run from the LTDNet repo root, for example:

    python demo/ltdnet_demo_server.py \
        --device cuda:0 \
        --host 0.0.0.0 \
        --port 8000

Then open http://SERVER_IP:8000/ in a browser.

The selectable models are defined in DEFAULT_MODEL_SPECS below. Extra models
can still be registered with repeated --model arguments if needed.
"""

import argparse
import os
import tempfile
from pathlib import Path

import mmcv
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from mmdet.apis import inference_detector, init_detector


AITODV2_CLASSES = (
    'airplane',
    'bridge',
    'storage-tank',
    'ship',
    'swimming-pool',
    'vehicle',
    'person',
    'wind-mill',
)


DEFAULT_MODEL_SPECS = {
    'baseline': {
        'name': 'baseline',
        'title': 'Baseline LTDNet 模型',
        'config': 'configs_ltdnet/ltdnet/LTDNet_AI_TODv2.py',
        'checkpoint': 'work_dirs/LTDNet_AI_TODv2/latest.pth',
    },
    'smallobj_head': {
        'name': 'smallobj_head',
        'title': 'SmallObj Head 精度/参数优化',
        'config': 'configs_ltdnet/ltdnet/LTDNet_AI_TODv2_14.py',
        'checkpoint': 'work_dirs/LTDNet_AI_TODv2_14/latest.pth',
    },
    'light_64ch': {
        'name': 'light',
        'title': 'Light 轻量化模型',
        'config': 'configs_ltdnet/ltdnet/LTDNet_AI_TODv2_v4.py',
        'checkpoint': 'work_dirs/LTDNet_AI_TODv2_v4/latest.pth',
    },
    # 'light_dwhead': {
    #     'name': 'light_dwhead',
    #     'title': 'Light DWHead 检测头轻量化',
    #     'config': 'configs_ltdnet/ltdnet/LTDNet_AI_TODv2_light_dwhead.py',
    #     'checkpoint': 'work_dirs/LTDNet_AI_TODv2_light_dwhead/latest.pth',
    # },
    # 'acc14_transfer': {
    #     'name': 'acc14_transfer',
    #     'title': 'Acc14 Transfer 精度增强',
    #     'config': 'configs_ltdnet/ltdnet/LTDNet_AI_TODv2_acc14_transfer.py',
    #     'checkpoint': 'work_dirs/LTDNet_AI_TODv2_acc14_transfer/latest.pth',
    # },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Start an LTDNet AI-TODv2 demo inference server.')
    parser.add_argument(
        '--config',
        default=None,
        help='Model config path.')
    parser.add_argument(
        '--checkpoint',
        default=None,
        help='Checkpoint path, for example work_dirs/xxx/latest.pth.')
    parser.add_argument(
        '--model',
        action='append',
        default=[],
        metavar='NAME=CONFIG=CHECKPOINT',
        help='Register one selectable model. Can be used multiple times.')
    parser.add_argument(
        '--device',
        default='cuda:0',
        help='Inference device, such as cuda:0 or cpu.')
    parser.add_argument(
        '--host',
        default='127.0.0.1',
        help='Server host.')
    parser.add_argument(
        '--port',
        type=int,
        default=8000,
        help='Server port.')
    parser.add_argument(
        '--max-boxes',
        type=int,
        default=3000,
        help='Maximum number of returned boxes after score filtering.')
    return parser.parse_args()


def parse_model_specs(args):
    specs = {
        name: spec.copy()
        for name, spec in DEFAULT_MODEL_SPECS.items()
    }
    if args.config and args.checkpoint:
        specs['default'] = {
            'name': 'default',
            'title': 'Default',
            'config': args.config,
            'checkpoint': args.checkpoint,
        }

    for item in args.model:
        parts = item.split('=', 2)
        if len(parts) != 3:
            raise ValueError(
                '--model must use NAME=CONFIG=CHECKPOINT format, got: '
                f'{item}')
        name, config, checkpoint = parts
        specs[name] = {
            'name': name,
            'title': name,
            'config': config,
            'checkpoint': checkpoint,
        }
    return specs


def build_app(args):
    app = FastAPI(title='LTDNet AI-TODv2 Demo Server')
    app.add_middleware(
        CORSMiddleware,
        allow_origins=['*'],
        allow_credentials=True,
        allow_methods=['*'],
        allow_headers=['*'],
    )

    model_specs = parse_model_specs(args)
    loaded_models = {}
    active_model_name = {'value': None}

    def load_model(model_name):
        if model_name not in model_specs:
            raise KeyError(f'Unknown model: {model_name}')
        if model_name in loaded_models:
            active_model_name['value'] = model_name
            return loaded_models[model_name]

        spec = model_specs[model_name]
        if not Path(spec['config']).is_file():
            raise FileNotFoundError(f'Config not found: {spec["config"]}')
        if not Path(spec['checkpoint']).is_file():
            raise FileNotFoundError(
                f'Checkpoint not found: {spec["checkpoint"]}')
        model = init_detector(
            spec['config'], spec['checkpoint'], device=args.device)
        if not hasattr(model, 'CLASSES') or model.CLASSES is None:
            model.CLASSES = AITODV2_CLASSES
        loaded_models[model_name] = model
        active_model_name['value'] = model_name
        return model

    def format_result(model, result, score_thr):
        boxes = []

        # Standard bbox result: list[np.ndarray], one array per class.
        if isinstance(result, tuple):
            bbox_result = result[0]
        else:
            bbox_result = result

        if not isinstance(bbox_result, (list, tuple)):
            raise TypeError(f'Unsupported result type: {type(result)}')

        class_names = getattr(model, 'CLASSES', AITODV2_CLASSES)
        for label_id, dets in enumerate(bbox_result):
            if dets is None or len(dets) == 0:
                continue
            dets = np.asarray(dets)
            label = (
                class_names[label_id]
                if label_id < len(class_names)
                else str(label_id)
            )
            for det in dets:
                score = float(det[4])
                if score < score_thr:
                    continue
                boxes.append({
                    'x1': float(det[0]),
                    'y1': float(det[1]),
                    'x2': float(det[2]),
                    'y2': float(det[3]),
                    'score': score,
                    'label': label,
                })

        boxes.sort(key=lambda item: item['score'], reverse=True)
        return boxes[:args.max_boxes]

    @app.get('/')
    def index():
        html_path = Path(__file__).with_name('ltdnet_aitodv2_demo.html')
        return FileResponse(html_path)

    @app.get('/demo')
    def demo_page():
        html_path = Path(__file__).with_name('ltdnet_aitodv2_demo.html')
        return FileResponse(html_path)

    @app.get('/health')
    def health():
        return {
            'ok': True,
            'device': args.device,
            'models': list(model_specs.values()),
            'loaded': list(loaded_models.keys()),
            'active': active_model_name['value'],
        }

    @app.get('/models')
    def models():
        return {
            'models': [
                {
                    'name': name,
                    'title': spec.get('title', name),
                    'config': spec['config'],
                    'checkpoint': spec['checkpoint'],
                    'config_exists': Path(spec['config']).is_file(),
                    'checkpoint_exists': Path(spec['checkpoint']).is_file(),
                    'loaded': name in loaded_models,
                }
                for name, spec in model_specs.items()
            ],
            'active': active_model_name['value'],
        }

    @app.post('/predict')
    async def predict(
        image: UploadFile = File(...),
        score_thr: float = Form(0.35),
        model_name: str = Form('ltdnet', alias='model'),
    ):
        if model_name not in model_specs:
            model_name = next(iter(model_specs))
        try:
            model = load_model(model_name)
        except (FileNotFoundError, KeyError) as exc:
            return {'boxes': [], 'error': str(exc)}

        suffix = Path(image.filename or 'image.jpg').suffix or '.jpg'
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await image.read())
            tmp_path = tmp.name

        try:
            img = mmcv.imread(tmp_path)
            if img is None:
                return {'boxes': [], 'error': 'failed to read image'}

            result = inference_detector(model, img)
            boxes = format_result(model, result, score_thr)
            return {
                'boxes': boxes,
                'image': {
                    'width': int(img.shape[1]),
                    'height': int(img.shape[0]),
                },
                'model': model_name,
            }
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            if args.device.startswith('cuda'):
                torch.cuda.empty_cache()

    return app


def main():
    args = parse_args()
    app = build_app(args)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
