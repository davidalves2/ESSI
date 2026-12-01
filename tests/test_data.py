import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from viper_data import annotations, load_manifest, prepare_dataset, verify_training_data


CAR = "Van 0 0 0 1 2 30 20 1 1 1 1 1 1 1\n"
IGNORED = "DontCare -1 -1 -10 2 4 22 16 -1 -1 -1 -1000 -1000 -1000 -10\n"


class KittiDataTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "data").mkdir()
        (self.root / "labels").mkdir()
        self.mapping = self.root / "drives.csv"
        rows = ["id,drive"]
        for index in range(9):
            image_id = f"{index:06d}"
            with Image.new("RGB", (32, 24)) as image:
                image.save(self.root / "data" / f"{image_id}.png")
            (self.root / "labels" / f"{image_id}.txt").write_text(CAR + IGNORED, encoding="utf-8")
            rows.append(f"{image_id},2011_09_26_drive_{index // 3:04d}_sync")
        self.mapping.write_text("\n".join(rows) + "\n", encoding="utf-8")
        self.prepared = self.root / "prepared"

    def prepare(self, limit=None):
        return prepare_dataset(self.root, self.mapping, self.prepared, 42, limit)

    def test_prepares_reproducible_nonoverlapping_groups(self):
        manifest = self.prepare(limit=7)
        second = prepare_dataset(self.root, self.mapping, self.root / "other", 42, 7)
        self.assertEqual(manifest, second)
        self.assertEqual(manifest, load_manifest(self.prepared / "manifest.json", self.root))
        self.assertEqual(len(manifest["samples"]), 7)
        drives = {split: set() for split in ("train", "val", "test")}
        for sample in manifest["samples"]:
            drives[sample["split"]].add(sample["drive"])
            self.assertEqual(sample["width"], 32)
            line = (self.prepared / "labels" / sample["split"] / f"{sample['id']}.txt").read_text()
            self.assertEqual(len(line.splitlines()), 1)
            self.assertEqual(line.split()[0], "0")
        self.assertTrue(all(drives.values()))
        self.assertEqual(len(set.union(*drives.values())), sum(map(len, drives.values())))
        self.assertEqual(
            sum(counts["raw_support"]["DontCare"] for counts in manifest["splits"].values()), 7
        )
        verify_training_data(self.prepared / "dataset.yaml", manifest)

    def test_detects_modified_original(self):
        manifest = self.prepare()
        sample = manifest["samples"][0]
        (self.root / sample["annotation"]).write_text(CAR, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"SHA-256 divergente.*000000\.txt"):
            load_manifest(self.prepared / "manifest.json", self.root)

    def test_detects_missing_source_pair(self):
        (self.root / "labels" / "000000.txt").unlink()
        with self.assertRaisesRegex(ValueError, r"falta a anotação de 000000"):
            self.prepare()
        self.assertFalse(self.prepared.exists())

    def test_detects_modified_converted_and_unlisted_image(self):
        manifest = self.prepare()
        sample = manifest["samples"][0]
        split, image_id = sample["split"], sample["id"]
        label = self.prepared / "labels" / split / f"{image_id}.txt"
        original = label.read_bytes()
        label.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, r"SHA-256 divergente.*000000\.txt"):
            verify_training_data(self.prepared, manifest)
        label.write_bytes(original)
        (self.prepared / "images" / split / "extra.png").touch()
        with self.assertRaisesRegex(ValueError, "conteúdo inesperado"):
            verify_training_data(self.prepared, manifest)

    def test_rejects_invalid_labels_with_file_and_line(self):
        label_path = self.root / "labels" / "000000.txt"
        for bad, expected in [
            (CAR.replace("Van", "Unrecognized"), "classe KITTI desconhecida"),
            (CAR.replace("30", "NaN"), "campos numéricos têm de ser finitos"),
            (CAR.replace("30", "33"), "fora da imagem"),
            ("Car 0 0\n", "15 campos"),
        ]:
            with self.subTest(label=bad):
                label_path.write_text(CAR + bad, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, rf"000000\.txt:2:.*{expected}"):
                    annotations(label_path, 32, 24)
        with self.assertRaisesRegex(ValueError, r"000000\.txt:2"):
            self.prepare()
        self.assertFalse(self.prepared.exists())

    def test_resolves_one_based_devkit_permutation(self):
        devkit = self.root / "devkit"
        devkit.mkdir()
        (devkit / "train_mapping.txt").write_text(
            "".join(f"2011_09_26 2011_09_26_drive_{i // 3:04d}_sync {i:010d}\n" for i in range(9)),
            encoding="utf-8",
        )
        (devkit / "train_rand.txt").write_text("9,1,2,3,4,5,6,7,8\n", encoding="utf-8")
        self.mapping = devkit
        manifest = self.prepare()
        self.assertEqual(manifest["mapping"]["format"], "kitti-devkit")
        self.assertEqual(manifest["samples"][0]["drive"], "2011_09_26_drive_0002")
        self.assertEqual(manifest["samples"][1]["drive"], "2011_09_26_drive_0000")


if __name__ == "__main__":
    unittest.main()
