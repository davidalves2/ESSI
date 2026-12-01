"""Adaptador YOLO e consumidor independente dos modelos ONNX do VIPER."""

import argparse
import ast
import json
import shutil
import time
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol


CLASSES = ("car", "pedestrian", "cyclist")
COCO_CLASSES = {"car": "car", "person": "pedestrian", "bicycle": "cyclist"}
NMS_IOU = 0.70
MAX_DETECTIONS = 300


class UnreadableImage(ValueError):
    """A imagem não foi lida ou descodificada."""


class Detector(Protocol):
    def train(
        self, data_yaml: Path, output_dir: Path, *, epochs: int, batch: int,
        seed: int, budget_seconds: float | None = None,
    ) -> Path: ...

    def predict(self, image: Path, *, confidence: float) -> list[dict]: ...

    def export(self, output_dir: Path) -> Path: ...


def _classes(names, baseline):
    names = dict(enumerate(names)) if isinstance(names, list) else names
    if not isinstance(names, dict) or set(names) != set(range(len(names))):
        raise ValueError("O modelo deve declarar nomes de classes com índices contíguos.")
    labels = COCO_CLASSES if baseline else {name: name for name in CLASSES}
    mapping = {index: labels[name] for index, name in names.items() if name in labels}
    if set(mapping.values()) != set(CLASSES):
        raise ValueError("O modelo não declara as três classes exigidas pelo VIPER.")
    return len(names), mapping


def _check_resolution(resolution):
    if resolution < 32 or resolution % 32:
        raise ValueError("A resolução YOLO deve ser um múltiplo positivo de 32.")


def _input_tensor(image, resolution):
    import cv2
    import numpy as np

    try:
        encoded = np.fromfile(image, dtype=np.uint8)
        pixels = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    except (OSError, cv2.error) as error:
        raise UnreadableImage(f"Imagem ilegível: {image}") from error
    if pixels is None:
        raise UnreadableImage(f"Imagem ilegível: {image}")

    height, width = pixels.shape[:2]
    gain = resolution / max(height, width)
    resized_width = max(round(width * gain), 1)
    resized_height = max(round(height * gain), 1)
    left = (resolution - resized_width) // 2
    top = (resolution - resized_height) // 2
    resized = cv2.resize(pixels, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    square = np.full((resolution, resolution, 3), 114, dtype=np.uint8)
    square[top:top + resized_height, left:left + resized_width] = resized
    tensor = np.ascontiguousarray(square[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255.0
    return tensor, (left, top, resized_width, resized_height)


def _iou_array(box, boxes):
    import numpy as np

    intersection = np.maximum(np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2]), 0)
    common = intersection.prod(axis=1)
    area = (box[2:] - box[:2]).prod()
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    return common / (area + areas - common)


def _decode(raw, geometry, names, confidence):
    import numpy as np

    class_count, mapping = names
    if raw.ndim != 3 or raw.shape[:2] != (1, 4 + class_count):
        raise ValueError(f"Saída inesperada para um detetor YOLOv8: {raw.shape}.")
    if not np.isfinite(raw).all():
        raise ValueError("Saída YOLO com valores não finitos.")
    candidates = raw[0].T
    classes = candidates[:, 4:].argmax(axis=1)
    scores = candidates[np.arange(len(candidates)), 4 + classes]
    selected = (scores >= confidence) & np.isin(classes, tuple(mapping))
    xywh, scores, classes = candidates[selected, :4], scores[selected], classes[selected]
    boxes = np.concatenate((xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), axis=1)
    valid = (xywh[:, 2] > 0) & (xywh[:, 3] > 0)
    order = np.flatnonzero(valid)
    order = order[np.argsort(-scores[order], kind="stable")]
    detections = []
    left, top, width, height = geometry
    while order.size and len(detections) < MAX_DETECTIONS:
        current = order[0]
        rest = order[1:]
        overlap = _iou_array(boxes[current], boxes[rest])
        order = rest[(classes[rest] != classes[current]) | (overlap <= NMS_IOU)]
        box = np.clip((boxes[current] - [left, top, left, top]) / [width, height, width, height], 0, 1)
        if box[0] < box[2] and box[1] < box[3]:
            detections.append({
                "label": mapping[classes[current]],
                "box": box.tolist(),
                "confidence": float(scores[current]),
            })
    return detections


class YoloDetector:
    def __init__(self, weights, *, baseline, resolution, device):
        from ultralytics import YOLO

        _check_resolution(resolution)
        self.weights = Path(weights).resolve(strict=True)
        self.resolution = resolution
        self.device = device
        self.model = YOLO(str(self.weights), task="detect")
        self.names = _classes(self.model.names, baseline)
        self.epoch_seconds = []
        self._network = None

    def train(self, data_yaml, output_dir, *, epochs, batch, seed, budget_seconds=None):
        from ultralytics.models.yolo.detect import DetectionTrainer

        deadline = None if budget_seconds is None else time.perf_counter() + budget_seconds
        self.epoch_seconds.clear()
        epoch_started = None

        class ViperDetectionTrainer(DetectionTrainer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                # O orquestrador gere o ciclo de vida e os parâmetros do único run MLflow.
                for callbacks in self.callbacks.values():
                    callbacks[:] = [
                        callback for callback in callbacks
                        if callback.__module__ != "ultralytics.utils.callbacks.mlflow"
                    ]

        def check_budget(_):
            if deadline is not None and time.perf_counter() >= deadline:
                raise TimeoutError(f"O treino e validação excederam {budget_seconds:g} s.")

        def start_epoch(trainer):
            nonlocal epoch_started
            check_budget(trainer)
            epoch_started = time.perf_counter()

        def record_epoch(trainer):
            nonlocal epoch_started
            check_budget(trainer)
            # O Ultralytics também emite este evento após validar novamente o melhor modelo.
            if epoch_started is not None:
                self.epoch_seconds.append(time.perf_counter() - epoch_started)
                epoch_started = None

        callbacks = {
            "on_train_epoch_start": start_epoch,
            "on_train_batch_start": check_budget,
            "on_val_batch_start": check_budget,
            "on_fit_epoch_end": record_epoch,
        }
        for event, callback in callbacks.items():
            self.model.add_callback(event, callback)
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.model.train(
                trainer=ViperDetectionTrainer, data=str(Path(data_yaml).resolve()),
                project=str(output_dir), name="ajuste",
                epochs=epochs, batch=batch, seed=seed, imgsz=self.resolution, device=self.device,
                workers=0, amp=False, deterministic=True, val=True, plots=False, cache=False,
            )
            check_budget(None)
        finally:
            for event, callback in callbacks.items():
                self.model.callbacks[event].remove(callback)
        trained_weights = Path(self.model.trainer.best)
        if not trained_weights.is_file():
            raise RuntimeError("O treino terminou sem produzir os pesos do candidato.")
        self.weights = trained_weights
        self.names = _classes(self.model.names, False)
        self._network = None
        return trained_weights

    def predict(self, image, *, confidence):
        import torch

        prepared, geometry = _input_tensor(image, self.resolution)
        if self._network is None:
            self._network = self.model.model.float().to(self.device).eval()
        with torch.inference_mode():
            output = self._network(torch.from_numpy(prepared).to(self.device))
        if isinstance(output, (list, tuple)):
            output = output[0]
        return _decode(output.cpu().numpy(), geometry, self.names, confidence)

    def export(self, output_dir):
        import onnx
        from ultralytics import YOLO

        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_dir) as temporary:
            checkpoint = Path(temporary) / "modelo.pt"
            shutil.copyfile(self.weights, checkpoint)
            exported = YOLO(str(checkpoint), task="detect").export(
                format="onnx", imgsz=self.resolution, batch=1, dynamic=False,
                nms=False, simplify=False, half=False, opset=17, device="cpu",
            )
            onnx.checker.check_model(str(exported))
            destination = output_dir / "modelo.onnx"
            Path(exported).replace(destination)
        return destination


class OnnxDetector:
    """Consumidor CPU em ONNX Runtime, sem dependências de PyTorch ou Ultralytics."""

    def __init__(self, path, *, resolution, baseline=False):
        from onnxruntime import InferenceSession

        _check_resolution(resolution)
        self.resolution = resolution
        self.session = InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].shape != [1, 3, resolution, resolution]:
            raise ValueError("A entrada ONNX não corresponde à resolução ou lote 1 configurados.")
        self.input_name = inputs[0].name
        metadata = self.session.get_modelmeta().custom_metadata_map
        names = metadata.get("names")
        if names is None:
            raise ValueError("O modelo ONNX não declara os nomes das classes.")
        self.names = _classes(ast.literal_eval(names), baseline)

    def predict(self, image, *, confidence):
        tensor, geometry = _input_tensor(image, self.resolution)
        output, = self.session.run(None, {self.input_name: tensor})
        return _decode(output, geometry, self.names, confidence)


def load_detector(adapter, weights, *, baseline, resolution, device) -> Detector:
    """Carrega o adaptador de referência ou uma fábrica Python configurada."""
    if adapter == "yolo":
        factory = YoloDetector
    else:
        module, separator, entry_point = adapter.partition(":")
        if not separator or not module or not entry_point:
            raise ValueError("Use o adaptador 'yolo' ou uma referência no formato módulo:fábrica.")
        factory = getattr(import_module(module), entry_point)
    return factory(weights, baseline=baseline, resolution=resolution, device=device)


def verify_detection_parity(expected, actual, *, min_iou=0.99, max_confidence_delta=0.01):
    import numpy as np

    if len(expected) != len(actual):
        raise ValueError(f"ONNX: o número de deteções mudou ({len(expected)} → {len(actual)}).")
    if not expected:
        return
    boxes = np.array([det["box"] for det in actual])
    matches = []
    for reference in expected:
        overlaps = _iou_array(np.array(reference["box"]), boxes)
        matches.append([
            j for j, det in enumerate(actual)
            if det["label"] == reference["label"] and overlaps[j] >= min_iou
            and abs(det["confidence"] - reference["confidence"]) <= max_confidence_delta
        ])

    owners = {}

    def assign(index, seen):
        for candidate in matches[index]:
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate not in owners or assign(owners[candidate], seen):
                owners[candidate] = index
                return True
        return False

    if any(not assign(index, set()) for index in range(len(expected))):
        raise ValueError("ONNX: deteções sem par de classe, confiança e IoU dentro da tolerância.")


def main():
    parser = argparse.ArgumentParser(description="Consumidor independente do modelo ONNX VIPER.")
    parser.add_argument("model", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--resolution", type=int, required=True)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--baseline", action="store_true", help="Mapear classes de um modelo COCO.")
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence deve estar entre 0 e 1.")
    detector = OnnxDetector(args.model, resolution=args.resolution, baseline=args.baseline)
    print(json.dumps(detector.predict(args.image, confidence=args.confidence), ensure_ascii=False))


if __name__ == "__main__":
    main()
