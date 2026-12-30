import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

import viper


class FixtureDetector:
    def __init__(self, weights, *, baseline, resolution, device):
        self.epoch_seconds = [0.01]

    def train(self, data, directory, **options):
        directory.mkdir()
        path = directory / "checkpoint.pt"
        path.write_text("fixture ajustada")
        return path

    def predict(self, image, *, confidence):
        return [{"label": "pedestrian", "box": [0.25, 0.25, 0.75, 0.75], "confidence": 0.9}]

    def export(self, directory):
        path = directory / "modelo.onnx"
        path.write_text("fixture exportada")
        return path


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "data").mkdir()
        (self.root / "labels").mkdir()
        mapping = ["id,drive"]
        for drive in range(5):
            for index in range(20):
                sample = f"{drive * 20 + index:06}"
                mapping.append(f"{sample},2011_09_26_drive_{drive:04}_sync")
                Image.new("RGB", (64, 64)).save(self.root / "data" / f"{sample}.png")
                (self.root / "labels" / f"{sample}.txt").write_text(
                    "Pedestrian 0 0 0 16 16 48 48 0 0 0 0 0 0 0\n", encoding="utf-8",
                )
        (self.root / "drive.csv").write_text("\n".join(mapping), encoding="utf-8")
        (self.root / "base.pt").write_text("fixture")
        config = self.root / "config.json"
        config.write_text(json.dumps({
            "dataset_root": ".", "drive_mapping": "drive.csv", "weights": "base.pt", "mlflow": False,
            "roi": [[0, 0], [1, 0], [1, 1], [0, 1]], "resolutions": [64, 32],
            "pedestrian_recall_threshold": 0.9,
        }), encoding="utf-8")
        self.config = viper.config_from(config)

    @patch("viper.verify_detection_parity")
    @patch("viper.OnnxDetector")
    @patch("viper.load_detector", side_effect=lambda adapter, weights, **options: FixtureDetector(weights, **options))
    def test_validation_then_test_review_and_export(self, loader, onnx, parity):
        onnx.return_value.predict.side_effect = FixtureDetector(None, baseline=False, resolution=64, device="cpu").predict
        run = viper.start(self.config)
        report = viper.audited_report(run, viper.events(run))
        self.assertEqual(report["selected"]["resolution"], 64)
        self.assertEqual(report["evaluation"]["candidato_teste"]["metrics"]["recall_peoes_roi"], 1.0)
        states = [e["step"] for e in viper.events(run)]
        self.assertLess(states.index("selecao"), states.index("baseline_teste"))
        with self.assertRaisesRegex(ValueError, "exige.*aprovação"):
            viper.export(run)
        with self.assertRaisesRegex(ValueError, "justificação"):
            viper.review(run, "Revisor", " ", approve=True)
        viper.review(run, "Revisor", "Critérios verificados.", approve=True)
        package = viper.export(run)
        self.assertEqual(parity.call_count, 20)
        self.assertTrue((package / "modelo.onnx").is_file())
        self.assertEqual(viper.events(run)[-1]["state"], "exportada")
        self.assertEqual(loader.call_count, 8)

    @patch("viper.load_detector")
    def test_invalid_dataset_is_logged_and_blocks_detector(self, loader):
        for path in (self.root / "labels").glob("*.txt"):
            path.write_text("Pedestrian 0 0 0 16 16 148 48 0 0 0 0 0 0 0\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            viper.start(self.config)
        run, = Path(self.config["output"]).iterdir()
        self.assertEqual(viper.events(run)[-1]["state"], "falhada")
        self.assertFalse((run / "relatorio.json").exists())
        loader.assert_not_called()

    def test_approval_rejects_missing_or_worse_metrics(self):
        baseline = {"decisoes_em_falta": 0, "recall_peoes_roi": .7, "taxa_paragens_falhadas": .15}
        candidate = {"decisoes_em_falta": 1, "recall_peoes_roi": .6, "taxa_paragens_falhadas": None}
        self.assertEqual(len(viper.approval_reasons(baseline, candidate)), 3)
        self.assertFalse(viper.approval_reasons(baseline, baseline))
