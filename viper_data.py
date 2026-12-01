"""Preparação e verificação de conjuntos KITTI 2D para o VIPER."""

import csv
import hashlib
import io
import json
import math
import random
import re
import shutil
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image


TARGET_CLASSES = {
    "Car": "car",
    "Van": "car",
    "Pedestrian": "pedestrian",
    "Person_sitting": "pedestrian",
    "Cyclist": "cyclist",
}
CLASS_NAMES = ("car", "pedestrian", "cyclist")
IGNORED_CLASSES = frozenset({"Truck", "Tram", "Misc", "DontCare"})
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
DRIVE_NAME = re.compile(r"(\d{4}_\d{2}_\d{2})_drive_(\d{4})(?:_sync|_extract)?")


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _manifest_sha256(manifest: dict) -> str:
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _digest_matches(path: Path, expected: str) -> None:
    if not path.is_file() or file_sha256(path) != expected:
        raise ValueError(f"Ficheiro ausente ou com SHA-256 divergente: {path}")


def annotations(path: Path, width: int, height: int) -> list[dict]:
    """Lê rótulos KITTI com caixas xyxy normalizadas, incluindo as regiões ignoradas."""
    with path.open(encoding="utf-8") as stream:
        return _parse_annotations(stream, path, width, height)


def _parse_annotations(lines, path: Path, width: int, height: int) -> list[dict]:
    records = []
    for number, text in enumerate(lines, start=1):
        fields = text.split()
        if not fields:
            continue
        where = f"{path}:{number}"
        if len(fields) != 15:
            raise ValueError(f"{where}: uma anotação KITTI train precisa de 15 campos.")
        label = fields[0]
        if label not in TARGET_CLASSES and label not in IGNORED_CLASSES:
            raise ValueError(f"{where}: classe KITTI desconhecida: {label}.")
        try:
            values = list(map(float, fields[1:]))
        except ValueError as error:
            raise ValueError(f"{where}: campo numérico inválido.") from error
        if not all(map(math.isfinite, values)):
            raise ValueError(f"{where}: todos os campos numéricos têm de ser finitos.")
        x1, y1, x2, y2 = values[3:7]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"{where}: caixa inválida ou fora da imagem {width}×{height}.")
        records.append({"label": label, "box": (x1 / width, y1 / height, x2 / width, y2 / height)})
    return records


def _drive_id(value: str, where: str) -> str:
    match = DRIVE_NAME.fullmatch(value)
    if match is None:
        raise ValueError(f"{where}: trajeto inválido: {value!r}; use AAAA_MM_DD_drive_NNNN.")
    day, drive = match.groups()
    try:
        date.fromisoformat(day.replace("_", "-"))
    except ValueError as error:
        raise ValueError(f"{where}: data inválida no trajeto {value!r}.") from error
    return f"{day}_drive_{drive}"


def _read_csv_mapping(path: Path) -> tuple[dict[str, str], dict]:
    content = path.read_bytes()
    source = {"format": "csv", "files": {path.name: hashlib.sha256(content).hexdigest()}}
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    if reader.fieldnames != ["id", "drive"]:
        raise ValueError(f"{path}: o CSV de trajetos deve ter o cabeçalho id,drive.")
    drives = {}
    for row in reader:
        where = f"{path}:{reader.line_num}"
        name, drive = row["id"], row["drive"]
        if name is None or drive is None or None in row or not re.fullmatch(r"\d{6}", name):
            raise ValueError(f"{where}: preencha um identificador KITTI de seis algarismos e o trajeto.")
        if name in drives:
            raise ValueError(f"{where}: imagem repetida no mapeamento: {name}.")
        drives[name] = _drive_id(drive, where)
    return drives, source


def _read_devkit_mapping(path: Path) -> tuple[dict[str, str], dict]:
    mapping_path = path / "train_mapping.txt"
    random_path = path / "train_rand.txt"
    mapping_bytes = mapping_path.read_bytes()
    random_bytes = random_path.read_bytes()
    source = {
        "format": "kitti-devkit",
        "files": {
            mapping_path.name: hashlib.sha256(mapping_bytes).hexdigest(),
            random_path.name: hashlib.sha256(random_bytes).hexdigest(),
        },
    }
    rows = mapping_bytes.decode("utf-8-sig").splitlines()
    try:
        order = [int(i) for i in re.split(r"[,\s]+", random_bytes.decode("utf-8-sig").strip())]
    except ValueError as error:
        raise ValueError(f"{random_path}: permutação KITTI inválida.") from error
    if len(order) != len(rows) or set(order) != set(range(1, len(rows) + 1)):
        raise ValueError(f"{random_path}: os índices devem formar uma permutação de 1 a {len(rows)}.")
    drives = {}
    seen_frames = set()
    for index, mapped in enumerate(order):
        fields = rows[mapped - 1].split()
        if not fields:
            continue
        where = f"{mapping_path}:{mapped}"
        if len(fields) != 3 or not fields[1].startswith(f"{fields[0]}_drive_") or not fields[2].isdigit():
            raise ValueError(f"{where}: esperava data, trajeto e número do fotograma.")
        drive = _drive_id(fields[1], where)
        frame = (drive, int(fields[2]))
        if frame in seen_frames:
            raise ValueError(f"{where}: fotograma repetido no mapeamento: {drive}/{fields[2]}.")
        drives[f"{index:06d}"] = drive
        seen_frames.add(frame)
    return drives, source


def _source_files(root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    for image_folder, label_folder in (("data", "labels"), ("image_2", "label_2")):
        if (root / image_folder).is_dir() and (root / label_folder).is_dir():
            break
    else:
        raise ValueError(f"{root}: esperava data/labels (FiftyOne) ou image_2/label_2 (KITTI).")
    images = {}
    for image in sorted((root / image_folder).iterdir()):
        if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if image.stem in images:
            raise ValueError(f"{image}: identificador de imagem repetido.")
        images[image.stem] = image
    labels = {label.stem: label for label in (root / label_folder).glob("*.txt") if label.is_file()}
    if not images:
        raise ValueError(f"{root}: nenhuma imagem KITTI foi encontrada.")
    if missing := sorted(images.keys() - labels.keys()):
        raise ValueError(f"{root / label_folder}: falta a anotação de {missing[0]}.")
    if orphaned := sorted(labels.keys() - images.keys()):
        raise ValueError(f"{root / image_folder}: falta a imagem de {orphaned[0]}.")
    return images, labels


def _split_images(drives: dict[str, str], seed: int, limit: int | None) -> dict[str, str]:
    groups = defaultdict(list)
    for image_id, drive in sorted(drives.items()):
        groups[drive].append(image_id)
    if len(groups) < len(SPLIT_RATIOS):
        raise ValueError("São necessários pelo menos três trajetos identificados para separar treino, validação e teste.")

    rng = random.Random(seed)
    ranked = sorted(groups)
    rng.shuffle(ranked)
    ranked.sort(key=lambda drive: len(groups[drive]), reverse=True)
    splits = {split: [] for split in SPLIT_RATIOS}
    desired = {split: ratio * len(drives) for split, ratio in SPLIT_RATIOS.items()}
    for position, drive in enumerate(ranked):
        empty = [split for split, ids in splits.items() if not ids]
        available = empty if len(ranked) - position == len(empty) else list(splits)
        split = max(available, key=lambda candidate: desired[candidate] - len(splits[candidate]))
        splits[split].extend(groups[drive])

    if limit is not None:
        if not len(SPLIT_RATIOS) <= limit <= len(drives):
            raise ValueError(f"O limite de imagens deve estar entre {len(SPLIT_RATIOS)} e {len(drives)}.")
        quotas = dict.fromkeys(splits, 1)
        for _ in range(limit - len(quotas)):
            available = [split for split in splits if quotas[split] < len(splits[split])]
            split = max(available, key=lambda candidate: limit * SPLIT_RATIOS[candidate] - quotas[candidate])
            quotas[split] += 1
        splits = {split: rng.sample(ids, quotas[split]) for split, ids in splits.items()}
    return {image_id: split for split, images in splits.items() for image_id in images}


def _yolo_labels(records: list[dict]) -> bytes:
    rows = []
    for record in records:
        label = TARGET_CLASSES.get(record["label"])
        if label is None:
            continue
        x1, y1, x2, y2 = record["box"]
        geometry = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
        coordinates = " ".join(format(value, ".15g") for value in geometry)
        rows.append(f"{CLASS_NAMES.index(label)} {coordinates}\n")
    return "".join(rows).encode("utf-8")


def _dataset_yaml() -> bytes:
    # Relativo ao próprio YAML para permitir mover o diretório sem alterar hashes.
    lines = [f"{split}: images/{split}" for split in SPLIT_RATIOS]
    lines.append("names:")
    lines.extend(f"  {index}: {name}" for index, name in enumerate(CLASS_NAMES))
    return ("\n".join(lines) + "\n").encode("utf-8")


def prepare_dataset(root: Path, mapping: Path, output: Path, seed: int, limit: int | None = None) -> dict:
    """Valida os dados selecionados e publica manifesto e dataset YOLO em output novo."""
    if output.exists():
        raise FileExistsError(f"{output}: a preparação precisa de um diretório de saída novo.")
    images, labels = _source_files(root)
    drives, mapping_source = _read_devkit_mapping(mapping) if mapping.is_dir() else _read_csv_mapping(mapping)
    mapped = {image_id: drives[image_id] for image_id in images.keys() & drives.keys()}
    selection = _split_images(mapped, seed, limit)
    samples = []
    target_support = {split: Counter(dict.fromkeys(CLASS_NAMES, 0)) for split in SPLIT_RATIOS}
    raw_support = {split: Counter() for split in SPLIT_RATIOS}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".viper-dados-", dir=output.parent) as temp:
        prepared = Path(temp) / "prepared"
        for split in SPLIT_RATIOS:
            (prepared / "images" / split).mkdir(parents=True)
            (prepared / "labels" / split).mkdir(parents=True)
        for image_id, split in sorted(selection.items()):
            image, label = images[image_id], labels[image_id]
            converted_image = prepared / "images" / split / image.name
            shutil.copyfile(image, converted_image)
            try:
                with Image.open(converted_image) as source:
                    source.load()
                    width, height = source.size
                    if source.mode != "RGB":
                        raise ValueError(f"esperava uma imagem RGB, recebeu {source.mode}")
            except (OSError, ValueError) as error:
                raise ValueError(f"{image}: imagem ilegível ou incompatível ({error}).") from error
            image_sha = file_sha256(converted_image)
            label_bytes = label.read_bytes()
            records = _parse_annotations(label_bytes.decode("utf-8").splitlines(), label, width, height)
            for record in records:
                raw_support[split][record["label"]] += 1
                if target := TARGET_CLASSES.get(record["label"]):
                    target_support[split][target] += 1
            yolo_bytes = _yolo_labels(records)
            (prepared / "labels" / split / f"{image_id}.txt").write_bytes(yolo_bytes)
            samples.append({
                "id": image_id,
                "image": image.relative_to(root).as_posix(),
                "annotation": label.relative_to(root).as_posix(),
                "drive": mapped[image_id],
                "split": split,
                "width": width,
                "height": height,
                "image_sha256": image_sha,
                "annotation_sha256": hashlib.sha256(label_bytes).hexdigest(),
                "yolo_label_sha256": hashlib.sha256(yolo_bytes).hexdigest(),
            })
        yaml_bytes = _dataset_yaml()
        (prepared / "dataset.yaml").write_bytes(yaml_bytes)
        counts = Counter(selection.values())
        manifest = {
            "schema_version": 1,
            "source": "KITTI Object Detection 2D train",
            "mapping": mapping_source,
            "excluded_without_drive": sorted(images.keys() - drives.keys()),
            "seed": seed,
            "limit": limit,
            "conversion_version": "kitti-2d-to-yolo/1",
            "classes": list(CLASS_NAMES),
            "dataset_yaml_sha256": hashlib.sha256(yaml_bytes).hexdigest(),
            "splits": {
                split: {
                    "images": counts[split],
                    "target_support": dict(target_support[split]),
                    "raw_support": dict(raw_support[split]),
                }
                for split in SPLIT_RATIOS
            },
            "samples": samples,
        }
        manifest["manifest_sha256"] = _manifest_sha256(manifest)
        (prepared / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        prepared.rename(output)
    return manifest


def _source_path(root: Path, relative: str) -> Path:
    if Path(relative).is_absolute():
        raise ValueError(f"Caminho absoluto no manifesto: {relative}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Caminho fora da origem do dataset: {relative}")
    return path


def load_manifest(path: Path, root: Path, *, verify: bool = True) -> dict:
    """Verifica a estrutura, os grupos e, por omissão, os hashes dos dados originais."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1
        or manifest.get("conversion_version") != "kitti-2d-to-yolo/1"
        or manifest.get("classes") != list(CLASS_NAMES)
        or manifest.get("manifest_sha256") != _manifest_sha256(manifest)
    ):
        raise ValueError(f"{path}: versão ou SHA-256 do manifesto inválido.")

    groups = {}
    seen = set()
    splits = Counter()
    for sample in manifest["samples"]:
        identifier = sample["id"]
        split = sample["split"]
        drive = sample["drive"]
        if identifier in seen or split not in SPLIT_RATIOS:
            raise ValueError(f"{path}: amostra repetida ou conjunto desconhecido: {identifier}.")
        if groups.setdefault(drive, split) != split:
            raise ValueError(f"{path}: o trajeto {drive} está presente em mais do que um conjunto.")
        if Path(sample["image"]).stem != identifier or Path(sample["annotation"]).stem != identifier:
            raise ValueError(f"{path}: par imagem/anotação incompatível com {identifier}.")
        seen.add(identifier)
        splits[split] += 1
        if verify:
            _digest_matches(_source_path(root, sample["image"]), sample["image_sha256"])
            _digest_matches(_source_path(root, sample["annotation"]), sample["annotation_sha256"])
    if set(splits) != set(SPLIT_RATIOS) or any(
        manifest["splits"][split]["images"] != count for split, count in splits.items()
    ):
        raise ValueError(f"{path}: manifesto com conjuntos vazios ou contagens divergentes.")
    return manifest


def verify_training_data(path: Path, manifest: dict) -> None:
    """Verifica YAML e materialização YOLO antes de os entregar ao detetor."""
    root = path if path.is_dir() else path.parent
    _digest_matches(root / "dataset.yaml", manifest["dataset_yaml_sha256"])
    expected = defaultdict(set)
    for sample in manifest["samples"]:
        split = sample["split"]
        image_name = Path(sample["image"]).name
        label_name = f"{sample['id']}.txt"
        for folder, name, digest in (
            ("images", image_name, sample["image_sha256"]),
            ("labels", label_name, sample["yolo_label_sha256"]),
        ):
            directory = root / folder / split
            _digest_matches(directory / name, digest)
            expected[directory].add(name)
    for directory, names in expected.items():
        if {entry.name for entry in directory.iterdir()} != names:
            raise ValueError(f"{directory}: conteúdo inesperado no dataset preparado.")
