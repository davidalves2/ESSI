import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from app_streamlit import (
    _run_summary,
    decision_label,
    load_local_runs,
    predict_uploaded_image,
    render_detections,
    run_local_inference,
)
from viper import events, read_json


ROI = [[0.25, 0.25], [0.75, 0.25], [0.75, 1.0], [0.25, 1.0]]
DEFAULT_DETECTIONS = object()


class FixtureDetector:
    def __init__(self, detections=DEFAULT_DETECTIONS, error=None):
        self.path = None
        self.confidence = None
        self.detections = (
            [{"label": "pedestrian", "box": [0.3, 0.3, 0.5, 0.5], "confidence": 0.9}]
            if detections is DEFAULT_DETECTIONS else detections
        )
        self.error = error

    def predict(self, image, *, confidence):
        self.path = Path(image)
        self.asserted_content = self.path.read_bytes()
        self.confidence = confidence
        if self.error is not None:
            raise self.error
        return self.detections


class StreamlitAppTests(unittest.TestCase):
    @staticmethod
    def image_bytes():
        buffer = BytesIO()
        Image.new("RGB", (64, 48), "black").save(buffer, format="PNG")
        return buffer.getvalue()

    def test_uploaded_image_uses_temporary_file_and_requested_confidence(self):
        detector = FixtureDetector()
        content = b"test image bytes"
        result = predict_uploaded_image(detector, content, "frame.PNG", confidence=0.4)
        self.assertEqual(detector.asserted_content, content)
        self.assertEqual(detector.confidence, 0.4)
        self.assertFalse(detector.path.exists())
        self.assertEqual(result[0]["label"], "pedestrian")

    def test_uploaded_image_rejects_empty_or_unsupported_files(self):
        detector = FixtureDetector()
        for content, name in ((b"image", "frame.gif"), (b"", "frame.png")):
            with self.subTest(name=name), self.assertRaises(ValueError):
                predict_uploaded_image(detector, content, name, confidence=0.25)
        self.assertIsNone(detector.path)

    def test_overlay_draws_roi_and_detection_on_a_copy(self):
        original = Image.new("RGB", (40, 40), "black")
        rendered = render_detections(
            original,
            [{"label": "pedestrian", "box": [0.3, 0.3, 0.5, 0.5], "confidence": 0.9}],
            ROI,
        )
        self.assertEqual(original.getpixel((20, 20)), (0, 0, 0))
        self.assertNotEqual(rendered.getpixel((10, 10)), (0, 0, 0))
        self.assertNotEqual(rendered.getpixel((12, 12)), (0, 0, 0))
        self.assertEqual(rendered.getpixel((0, 0)), (0, 0, 0))

    def test_stop_labels_distinguish_stop_continue_and_missing_prediction(self):
        detection = {"label": "pedestrian", "box": [0.4, 0.4, 0.6, 0.8], "confidence": 0.9}
        self.assertEqual(decision_label([detection], ROI, 0.25), "STOP")
        self.assertEqual(decision_label([], ROI, 0.25), "NO-STOP")
        self.assertEqual(decision_label(None, ROI, 0.25), "NO DECISION")

    def test_successful_inference_creates_run_and_saves_detection_result(self):
        with TemporaryDirectory() as temporary:
            model = FixtureDetector()
            inference = run_local_inference(
                temporary, model, self.image_bytes(), "frame.png", ROI, 0.4,
            )
            result = read_json(inference["directory"] / "resultado.json")
            history = events(inference["directory"])

            self.assertEqual(inference["directory"].parent, Path(temporary))
            self.assertEqual(inference["run_id"], inference["directory"].name)
            self.assertEqual(result["run_id"], inference["run_id"])
            self.assertEqual(result["image_filename"], "frame.png")
            self.assertEqual((result["image_width"], result["image_height"]), (64, 48))
            self.assertEqual(result["stop_decision"], "STOP")
            self.assertEqual(result["detection_count"], 1)
            self.assertEqual(result["detections"][0]["label"], "pedestrian")
            self.assertEqual(result["detections"][0]["confidence"], 0.9)
            self.assertEqual(result["confidence_threshold"], 0.4)
            self.assertGreaterEqual(result["latency_ms"], 0)
            self.assertEqual([event["state"] for event in history], ["iniciada", "concluida"])
            completed = history[-1]
            self.assertEqual(completed["image_dimensions"], {"width": 64, "height": 48})
            self.assertEqual(completed["detection_count"], 1)
            self.assertEqual(completed["detections"], [{"label": "pedestrian", "confidence": 0.9}])
            self.assertEqual(completed["stop_decision"], "STOP")

    def test_no_stop_is_journaled_without_an_inference_monitoring_warning(self):
        with TemporaryDirectory() as temporary:
            inference = run_local_inference(
                temporary, FixtureDetector(detections=[]), self.image_bytes(),
                "empty.png", ROI, 0.25,
            )
            history = events(inference["directory"])
            result = read_json(inference["directory"] / "resultado.json")

            self.assertEqual(result["stop_decision"], "NO-STOP")
            self.assertEqual(history[-1]["state"], "concluida")
            self.assertEqual(history[-1]["stop_decision"], "NO-STOP")
            self.assertFalse(any(event["step"] == "monitorizacao" for event in history))

    def test_missing_decision_creates_monitoring_event(self):
        with TemporaryDirectory() as temporary:
            inference = run_local_inference(
                temporary, FixtureDetector(detections=None), self.image_bytes(),
                "missing.png", ROI, 0.25,
            )
            history = events(inference["directory"])
            result = read_json(inference["directory"] / "resultado.json")

            self.assertIsNone(result["stop_decision"])
            self.assertIsNone(result["detection_count"])
            self.assertEqual(history[1]["state"], "concluida")
            self.assertEqual(history[1]["stop_decision"], None)
            self.assertEqual(history[2]["step"], "monitorizacao")
            self.assertEqual(history[2]["state"], "investigar")
            self.assertIn("Decisão", history[2]["reason"])

    def test_failed_inference_is_journaled_and_reported_to_caller(self):
        with TemporaryDirectory() as temporary:
            model = FixtureDetector(error=RuntimeError("model unavailable"))
            with self.assertRaisesRegex(RuntimeError, "model unavailable"):
                run_local_inference(
                    temporary, model, self.image_bytes(), "failed.png", ROI, 0.25,
                )

            run_directories = list(Path(temporary).iterdir())
            self.assertEqual(len(run_directories), 1)
            history = events(run_directories[0])
            self.assertEqual(history[0]["state"], "iniciada")
            self.assertEqual(history[1]["state"], "falhada")
            self.assertIn("model unavailable", history[1]["error"])
            self.assertEqual(history[2]["step"], "monitorizacao")
            self.assertEqual(history[2]["state"], "investigar")
            self.assertEqual(history[2]["reason"], "Falha de inferência")
            run = load_local_runs(temporary)[0]
            summary = _run_summary(run)
            self.assertEqual(summary["state"], "falhada")
            self.assertEqual(summary["image_filename"], "failed.png")
            self.assertGreaterEqual(summary["inference_latency_ms"], 0)

    def test_baseline_load_failure_is_journaled(self):
        with TemporaryDirectory() as temporary:
            def fail_to_load():
                raise FileNotFoundError("baseline weights unavailable")

            with self.assertRaisesRegex(FileNotFoundError, "baseline weights unavailable"):
                run_local_inference(
                    temporary, None, self.image_bytes(), "load-failed.png",
                    ROI, 0.25, model_loader=fail_to_load,
                )

            run = load_local_runs(temporary)[0]
            self.assertEqual(run["events"][0]["state"], "investigar")
            failure = next(event for event in run["events"] if event["state"] == "falhada")
            self.assertEqual(failure["image_filename"], "load-failed.png")
            self.assertIsNone(failure["latency_ms"])
            self.assertGreaterEqual(failure["elapsed_ms"], 0)

    def test_inference_runs_are_independently_discoverable(self):
        with TemporaryDirectory() as temporary:
            first = run_local_inference(
                temporary, FixtureDetector(), self.image_bytes(), "one.png", ROI, 0.25,
            )
            second = run_local_inference(
                temporary, FixtureDetector(detections=[]), self.image_bytes(),
                "two.png", ROI, 0.25,
            )
            runs = load_local_runs(temporary)

            self.assertNotEqual(first["run_id"], second["run_id"])
            self.assertEqual({run["id"] for run in runs}, {first["run_id"], second["run_id"]})
            self.assertEqual(
                {run["result"]["stop_decision"] for run in runs}, {"STOP", "NO-STOP"},
            )
            summary = _run_summary(next(run for run in runs if run["id"] == first["run_id"]))
            self.assertEqual(summary["image_filename"], "one.png")
            self.assertEqual(summary["stop_decision"], "STOP")
            self.assertEqual(summary["detection_count"], 1)
            self.assertGreaterEqual(summary["inference_latency_ms"], 0)

    def test_local_runs_include_incomplete_runs_and_monitoring_events(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "run-1"
            run.mkdir()
            report = {
                "selected": {"resolution": 320},
                "evaluation": {"candidato_teste": {"metrics": {"recall_peoes_roi": 0.6}}},
            }
            report_bytes = json.dumps(report).encode("utf-8")
            (run / "relatorio.json").write_bytes(report_bytes)
            (run / "events.jsonl").write_text(
                json.dumps({"timestamp": "2027-01-01T09:00:00+00:00",
                            "step": "execucao", "state": "avaliada",
                            "report_sha256": hashlib.sha256(report_bytes).hexdigest()}) + "\n"
                + json.dumps({"timestamp": "2027-01-01T10:00:00+00:00",
                              "step": "candidato_teste", "state": "investigar",
                              "reason": "latency"}) + "\n",
                encoding="utf-8",
            )
            incomplete = root / "run-2"
            incomplete.mkdir()
            (incomplete / "events.jsonl").write_text(
                json.dumps({"timestamp": "2027-01-02T10:00:00+00:00",
                            "step": "execucao", "state": "falhada"}) + "\n",
                encoding="utf-8",
            )

            runs = load_local_runs(root)
            self.assertEqual([item["id"] for item in runs], ["run-2", "run-1"])
            self.assertEqual(runs[0]["report"], None)
            self.assertEqual(runs[1]["report"]["selected"]["resolution"], 320)
            self.assertEqual(runs[1]["events"][0]["reason"], "latency")
            self.assertIsNone(runs[1]["result"])

    def test_corrupt_run_event_log_is_reported(self):
        with TemporaryDirectory() as temporary:
            run = Path(temporary) / "run-bad"
            run.mkdir()
            (run / "events.jsonl").write_text("{invalid json}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Diário inválido"):
                load_local_runs(run.parent)


if __name__ == "__main__":
    unittest.main()
