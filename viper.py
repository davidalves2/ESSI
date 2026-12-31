"""Pipeline local VIPER. Consulte o README para o protocolo e os comandos."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import getpass
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from uuid import uuid4

from viper_data import annotations, load_manifest, prepare_dataset, verify_training_data
from viper_metrics import avaliar, decisao_paragem, intervalo_wilson, validar_roi
from viper_model import OnnxDetector, UnreadableImage, load_detector, verify_detection_parity


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record(directory, step, state, **fields):
    event = {
        "schema": 1, "run_id": directory.name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "step": step, "state": state, **fields,
    }
    with (directory / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def events(directory):
    return [json.loads(line) for line in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines()]


@contextmanager
def review_lock(directory):
    path = directory / ".review.lock"
    try:
        lock = path.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise ValueError("Já existe uma operação de revisão ou exportação nesta execução.") from exc
    try:
        with lock:
            lock.write(f"{os.getpid()}\n")
        yield
    finally:
        path.unlink()


def config_from(path):
    config = read_json(path)
    required = {"dataset_root", "drive_mapping", "weights", "roi"}
    defaults = {
        "output": "resultados/viper", "adapter": "yolo", "seed": 42, "device": "cpu",
        "resolutions": [640, 320], "confidence": 0.25, "ap_confidence": 0.001,
        "epochs": 1, "batch": 1, "training_budget_seconds": 3600,
        "limit": None, "experiment": "viper-kitti-2d", "mlflow": True,
        "pedestrian_recall_threshold": None,
    }
    if not isinstance(config, dict) or not required <= config.keys():
        raise ValueError(f"A configuração deve incluir {', '.join(sorted(required))}.")
    unknown = config.keys() - required - defaults.keys()
    if unknown:
        raise ValueError(f"Campos de configuração desconhecidos: {', '.join(sorted(unknown))}.")
    config = {**defaults, **config}
    for key in ("dataset_root", "drive_mapping", "output", "weights"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key}: indique um caminho.")
        config[key] = str((path.parent / Path(os.path.expandvars(config[key])).expanduser()).resolve())
    for key in ("adapter", "device", "experiment"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"{key}: indique um valor não vazio.")
    for key in ("epochs", "batch", "training_budget_seconds"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key}: indique um inteiro positivo.")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed: indique um inteiro sem sinal de 32 bits.")
    if config["limit"] is not None and (type(config["limit"]) is not int or config["limit"] < 3):
        raise ValueError("limit: indique pelo menos três imagens ou null.")
    resolutions = config["resolutions"]
    if (not isinstance(resolutions, list) or len(resolutions) != 2
            or any(type(size) is not int or size < 32 or size % 32 for size in resolutions)
            or resolutions[0] == resolutions[1]):
        raise ValueError("resolutions: indique duas resoluções distintas múltiplas de 32.")
    for key in ("ap_confidence", "confidence"):
        if type(config[key]) not in (float, int) or not 0 < config[key] <= 1:
            raise ValueError(f"{key}: indique um valor entre 0 (exclusivo) e 1.")
    if config["ap_confidence"] > config["confidence"]:
        raise ValueError("ap_confidence deve ser menor ou igual a confidence.")
    if type(config["mlflow"]) is not bool:
        raise ValueError("mlflow: use true ou false.")
    threshold = config["pedestrian_recall_threshold"]
    if threshold is not None and (type(threshold) not in (float, int) or not 0 < threshold <= 1):
        raise ValueError("pedestrian_recall_threshold: indique um valor entre 0 (exclusivo) e 1, ou null.")
    validar_roi(config["roi"])
    return config


def provenance():
    files = ("viper.py", "viper_data.py", "viper_metrics.py", "viper_model.py")
    source = Path(__file__).resolve().parent
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=source, text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    versions = {"python": platform.python_version()}
    for package in ("ultralytics", "torch", "numpy", "opencv-python", "Pillow", "psutil",
                    "mlflow", "onnx", "onnxruntime", "fiftyone"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return {"git": commit, "code_sha256": {name: sha256(source / name) for name in files},
            "versions": versions, "system": platform.platform(), "cpu": platform.processor()}


@contextmanager
def peak_memory():
    import psutil

    process = psutil.Process()
    peak = [process.memory_info().rss]
    stop = threading.Event()

    def sample():
        while not stop.wait(0.02):
            peak[0] = max(peak[0], process.memory_info().rss)

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        yield peak
    finally:
        stop.set()
        worker.join()
        peak[0] = max(peak[0], process.memory_info().rss)


def detector(config, weights, size, *, baseline=False):
    return load_detector(config["adapter"], weights, baseline=baseline, resolution=size, device=config["device"])


def ensure_weight(path):
    if not path.is_file():
        raise ValueError(f"Pesos locais em falta: {path}. Consulte o README para os obter.")


def evaluate_set(model, data, root, split, config):
    items, predictions, timings = [], {}, {}
    started = time.perf_counter()
    for sample in data["samples"]:
        if sample["split"] != split:
            continue
        image_id = sample["id"]
        image = root / sample["image"]
        labels = annotations(root / sample["annotation"], sample["width"], sample["height"])
        items.append({"id": image_id, "width": sample["width"], "height": sample["height"], "detections": labels})
        try:
            start = time.perf_counter()
            predictions[image_id] = model.predict(image, confidence=config["ap_confidence"])
            timings[image_id] = (time.perf_counter() - start) * 1000
        except (OSError, UnreadableImage):
            predictions[image_id] = None
    result = avaliar(items, predictions, config["roi"], confianca=config["confidence"])
    for item in result["por_imagem"]:
        item["latencia_ms"] = timings.get(item["id"])
    result["latencia_media_ms"] = statistics.mean(timings.values()) if timings else None
    result["tempo_avaliacao_s"] = time.perf_counter() - started
    return result


def save_evaluation(directory, name, result, tracker):
    data = result.copy()
    rows = data.pop("por_imagem")
    details = directory / f"{name}.por_imagem.json"
    write_json(details, rows)
    report = directory / f"{name}.metricas.json"
    write_json(report, data)
    if tracker:
        tracker.log_metrics(flat_metrics(name, data))
        for path in (details, report):
            tracker.log_artifact(str(path), "avaliacao")
    return {"metrics": data, "details": details.name, "details_sha256": sha256(details)}


def flat_metrics(prefix, data):
    metrics = {}
    for key, value in data.items():
        name = f"{prefix}.{key}"
        if isinstance(value, dict):
            metrics.update(flat_metrics(name, value))
        elif type(value) in (int, float) and math.isfinite(value):
            metrics[name] = value
    return metrics


def log_report(tracker, directory, files, *, location=None):
    if tracker:
        for name in files:
            tracker.log_artifact(str(directory / name), location)


MAX_RECALL_DROP = 0.10


def monitor(directory, name, metrics, reference=None, reference_recall=None):
    if metrics["decisoes_em_falta"]:
        record(directory, name, "investigar", reason="Decisões em falta", count=metrics["decisoes_em_falta"])
    latency = metrics["latencia_media_ms"]
    if reference and latency is not None and latency > 1.2 * reference:
        record(directory, name, "investigar", reason="Latência > 120% da referência na validação",
               value=latency, reference=reference)
    recall = metrics["recall_peoes_roi"]
    if reference_recall is not None and recall is not None and reference_recall - recall > MAX_RECALL_DROP + 1e-9:
        record(directory, name, "investigar", reason="Recall de peões na ROI abaixo da referência",
               value=recall, reference=reference_recall, max_drop=MAX_RECALL_DROP)


def train_variant(directory, config, manifest, size, initial, *, pilot=False):
    verify_training_data(directory / "dados", manifest)
    for split in ("train", "val", "test"):
        (directory / "dados" / "labels" / f"{split}.cache").unlink(missing_ok=True)
    model = detector(config, initial, size, baseline=True)
    start = time.perf_counter()
    with peak_memory() as peak:
        weights = model.train(
            directory / "dados/dataset.yaml", directory / f"treino-{size}",
            epochs=1 if pilot else config["epochs"], batch=config["batch"],
            seed=config["seed"], budget_seconds=config["training_budget_seconds"],
        )
    elapsed = time.perf_counter() - start
    if elapsed > config["training_budget_seconds"]:
        record(directory, "treino", "investigar", reason="Orçamento de treino excedido",
               resolution=size, elapsed_seconds=elapsed, budget_seconds=config["training_budget_seconds"])
        raise ValueError("Orçamento de treino excedido. Reduza a amostra ou o número de épocas.")
    vetted = directory / f"candidato-{size}.pt"
    shutil.copyfile(weights, vetted)
    return {
        "weights": vetted.name, "sha256": sha256(vetted), "resolution": size,
        "duration_s": elapsed, "epoch_seconds": list(getattr(model, "epoch_seconds", [])),
        "peak_rss_mib": peak[0] / 1024**2,
    }


def candidate_key(metrics):
    def number(key, default):
        value = metrics[key]
        return default if value is None else value

    return (
        -metrics["decisoes_em_falta"],
        number("recall_peoes_roi", -1),
        -number("taxa_paragens_falhadas", 2),
        number("mAP_50_95", -1),
    )


def approval_reasons(baseline, candidate):
    reasons = []
    if baseline["decisoes_em_falta"] or candidate["decisoes_em_falta"]:
        reasons.append("A avaliação do teste contém decisões em falta.")
    for key in ("recall_peoes_roi", "taxa_paragens_falhadas"):
        ref, observed = baseline[key], candidate[key]
        if ref is None or observed is None:
            reasons.append(f"Sem suporte positivo para {key} no teste.")
        elif (key == "recall_peoes_roi" and observed < ref) or (key == "taxa_paragens_falhadas" and observed > ref):
            reasons.append(f"O candidato não atinge a baseline em {key}.")
    return reasons


def threshold_reasons(config, candidate):
    """Limiar absoluto do RNF-06: sem valor definido, avalia-se mas não se aprova."""
    # As execuções anteriores a este campo não o têm na configuração.
    threshold, observed = config.get("pedestrian_recall_threshold"), candidate["recall_peoes_roi"]
    if threshold is None:
        return ["Defina pedestrian_recall_threshold na configuração antes de aprovar um modelo."]
    if observed is not None and observed < threshold:
        return [f"recall_peoes_roi = {observed:.4f}, abaixo do limiar {threshold}."]
    return []  # A falta de medição já é recusada por approval_reasons.


def load_zones(path):
    zones = read_json(path)
    if not isinstance(zones, dict) or len(zones) < 2:
        raise ValueError(f"{path}: indique pelo menos duas zonas, no formato nome: polígono.")
    for name, roi in zones.items():
        try:
            validar_roi(roi)
        except ValueError as exc:
            raise ValueError(f"Zona {name}: {exc}") from exc
    return zones


def compare_zones(config, zones):
    """Compara zonas de paragem com a baseline, só na validação e sem treinar.

    Prepara os dados como uma execução normal, para a divisão ser a mesma. O
    detetor corre uma vez por imagem; só a contagem se repete para cada zona.
    """
    root, initial = Path(config["dataset_root"]), Path(config["weights"])
    ensure_weight(initial)
    with tempfile.TemporaryDirectory(prefix="viper-zonas-") as temp:
        data_dir = Path(temp) / "dados"
        prepare_dataset(root, Path(config["drive_mapping"]), data_dir, config["seed"], config["limit"])
        manifest = load_manifest(data_dir / "manifest.json", root)
        manifest_hash = sha256(data_dir / "manifest.json")
    resolution = config["resolutions"][0]
    model = detector(config, initial, resolution, baseline=True)
    rows = evaluate_set(model, manifest, root, "val", config)["por_imagem"]
    items = [{"id": r["id"], "width": r["width"], "height": r["height"], "detections": r["deteccoes"]} for r in rows]
    predictions = {r["id"]: r["previsoes"] for r in rows}
    results = {}
    for name, roi in zones.items():
        metrics = avaliar(items, predictions, roi, confianca=config["confidence"])
        recall, support = metrics["recall_peoes_roi"], metrics["suporte_peoes_roi"]
        seen = round(recall * support) if support else 0
        results[name] = {
            "roi": roi, "peoes_na_zona": support, "peoes_vistos": seen, "recall_peoes_roi": recall,
            "margem_erro_95": intervalo_wilson(seen, support),
            # Arredondado para baixo, para a própria baseline cumprir o limiar.
            "pedestrian_recall_threshold": math.floor(recall * 10000) / 10000 if recall else None,
            **{key: metrics[key] for key in ("taxa_paragens_falhadas", "suporte_paragens",
                                             "taxa_paragens_desnecessarias", "suporte_sem_paragem",
                                             "decisoes_em_falta")},
        }
    report = {
        "schema": 1, "timestamp": datetime.now(timezone.utc).isoformat(), "split": "val", "imagens": len(items),
        "resolution": resolution, "config": config, "manifest_sha256": manifest_hash,
        "weights_sha256": sha256(initial), "source": provenance(), "zonas": results,
    }
    folder = Path(config["output"]).parent / "zonas"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid4().hex}.json"
    write_json(path, report)
    return path


def print_zones(report):
    def percent(value):
        return "sem dados" if value is None else f"{value:.1%}"

    print(f"Baseline em {report['imagens']} imagens de validação. As imagens de teste não foram usadas.\n")
    print(f"{'Zona':<14}{'Peões vistos':>14}{'Recall':>11}{'Margem 95 %':>18}{'Par. falhadas':>15}"
          f"{'Par. desnec.':>14}{'Limiar':>9}")
    for name, zone in report["zonas"].items():
        margin = zone["margem_erro_95"]
        margin = f"{margin[0]:.1%} a {margin[1]:.1%}" if margin else "sem dados"
        seen = f"{zone['peoes_vistos']} de {zone['peoes_na_zona']}"
        threshold = zone["pedestrian_recall_threshold"]
        print(f"{name:<14}{seen:>14}{percent(zone['recall_peoes_roi']):>11}{margin:>18}"
              f"{percent(zone['taxa_paragens_falhadas']):>15}{percent(zone['taxa_paragens_desnecessarias']):>14}"
              f"{'-' if threshold is None else threshold:>9}")
    print("\nCopie para a configuração a roi e o pedestrian_recall_threshold da zona escolhida,"
          "\ne mantenha seed, limit, resolutions e confidence.")


def workflow(directory, config, initial, tracker, *, pilot=False):
    root = Path(config["dataset_root"])
    data_dir = directory / "dados"
    record(directory, "preparacao", "iniciada")
    prepare_dataset(root, Path(config["drive_mapping"]), data_dir, config["seed"], config["limit"])
    manifest = load_manifest(data_dir / "manifest.json", root)
    manifest_hash = sha256(data_dir / "manifest.json")
    record(directory, "preparacao", "concluida", manifest_sha256=manifest_hash)
    if tracker:
        tracker.log_param("manifest_sha256", manifest_hash)
    log_report(tracker, data_dir, ("manifest.json",), location="dados")

    ensure_weight(initial)
    initial_hash = sha256(initial)
    weights = directory / "pesos-iniciais.pt"
    shutil.copyfile(initial, weights)
    if sha256(weights) != initial_hash:
        raise ValueError("Os pesos iniciais foram alterados durante a cópia.")
    if tracker:
        tracker.log_param("initial_weights_sha256", initial_hash)
    first_size = config["resolutions"][0]
    trained = []
    if pilot:
        info = train_variant(directory, config, manifest, first_size, weights, pilot=True)
        recommended = int(config["training_budget_seconds"] // info["duration_s"])
        write_json(directory / "piloto.json", {**info, "estimativa_epocas": recommended})
        log_report(tracker, directory, ("piloto.json",))
        if tracker:
            tracker.log_metrics(flat_metrics("piloto", info))
        record(directory, "piloto", "concluido", estimated_epochs=recommended)
        return

    evaluations = {}

    def evaluate(name, checkpoint, resolution, split, *, baseline=False):
        checkpoint_path = directory / checkpoint
        model = detector(config, checkpoint_path, resolution, baseline=baseline)
        result = evaluate_set(model, manifest, root, split, config)
        evaluations[name] = save_evaluation(directory, name, result, tracker)
        record(directory, name, "avaliado", metrics=f"{name}.metricas.json")
        return evaluations[name]["metrics"]

    record(directory, "validacao", "iniciada")
    baseline_val = evaluate("baseline_val", weights.name, first_size, "val", baseline=True)
    monitor(directory, "baseline_val", baseline_val)
    for size in config["resolutions"]:
        record(directory, "treino", "iniciado", resolution=size)
        info = train_variant(directory, config, manifest, size, weights)
        scores = evaluate(f"candidato_{size}_val", info["weights"], size, "val")
        monitor(directory, f"candidato_{size}_val", scores)
        trained.append({**info, "validation": f"candidato_{size}_val"})
        record(directory, "treino", "concluido", **info)
        if tracker:
            tracker.log_metrics(flat_metrics(f"treino_{size}", info))
    selected = max(trained, key=lambda item: candidate_key(evaluations[item["validation"]]["metrics"]))
    write_json(directory / "selecao.json", selected)
    record(directory, "selecao", "congelada", **selected)
    log_report(tracker, directory, ("selecao.json",))
    if tracker:
        tracker.log_artifact(str(directory / selected["weights"]), "modelo")

    load_manifest(data_dir / "manifest.json", root)
    if sha256(data_dir / "manifest.json") != manifest_hash:
        raise ValueError("O manifesto mudou após a seleção.")
    if sha256(directory / selected["weights"]) != selected["sha256"] or sha256(weights) != initial_hash:
        raise ValueError("Os pesos mudaram após a seleção.")
    baseline_test = evaluate("baseline_teste", weights.name, first_size, "test", baseline=True)
    candidate_test = evaluate("candidato_teste", selected["weights"], selected["resolution"], "test")
    selected_val = evaluations[selected["validation"]]["metrics"]
    monitor(directory, "baseline_teste", baseline_test, baseline_val["latencia_media_ms"],
            baseline_val["recall_peoes_roi"])
    monitor(directory, "candidato_teste", candidate_test, selected_val["latencia_media_ms"],
            selected_val["recall_peoes_roi"])
    refusal = approval_reasons(baseline_test, candidate_test) + threshold_reasons(config, candidate_test)
    report = {
        "schema": 1, "run_id": directory.name, "purpose": "Avaliação académica offline de deteção 2D e regra ROI",
        "dataset": "KITTI Object Detection 2D", "manifest": "dados/manifest.json", "manifest_sha256": manifest_hash,
        "config": config, "source": read_json(directory / "proveniencia.json"),
        "initial_weights_sha256": initial_hash,
        "training": trained, "selected": selected, "evaluation": evaluations, "approval_blockers": refusal,
        "limitations": [
            "Imagens de Karlsruhe e arredores com cobertura limitada de clima e de classes.",
            "COCO bicycle é uma aproximação para Cyclist do KITTI, que inclui a pessoa.",
            "A decisão sobre imagem estática e ROI é uma simulação académica.",
        ],
    }
    write_json(directory / "relatorio.json", report)
    log_report(tracker, directory, ("relatorio.json",))
    record(directory, "execucao", "avaliada", report_sha256=sha256(directory / "relatorio.json"))


def start(config, *, pilot=False):
    from contextlib import nullcontext

    tracker = None
    if config["mlflow"]:
        import mlflow

        tracker = mlflow
        uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
        sqlite_prefix = "sqlite:///"
        if uri.startswith(sqlite_prefix) and "?" not in uri:
            path = uri[len(sqlite_prefix):]
            if path != ":memory:":
                uri = sqlite_prefix + Path(path).resolve().as_posix()
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(config["experiment"])
    session = tracker.start_run(run_name="piloto" if pilot else "viper") if tracker else nullcontext()
    with session as run:
        directory = Path(config["output"]) / (run.info.run_id if run else uuid4().hex)
        directory.mkdir(parents=True)
        print(f"Execução: {directory}")
        author = getpass.getuser()
        record(directory, "execucao", "iniciada", author=author, pilot=pilot)
        try:
            write_json(directory / "config.json", config)
            write_json(directory / "proveniencia.json", provenance())
            if tracker:
                tracker.log_params({key: value for key, value in config.items()
                                    if key not in ("output", "dataset_root", "drive_mapping", "weights", "mlflow")})
                tracker.set_tag("viper.author", author)
                write_json(directory / "tracking.json", {"uri": tracker.get_tracking_uri()})
            log_report(tracker, directory, ("config.json", "proveniencia.json"))
            workflow(directory, config, Path(config["weights"]), tracker, pilot=pilot)
        except (Exception, KeyboardInterrupt) as exc:
            record(directory, "execucao", "falhada", error=f"{type(exc).__name__}: {exc}", author=author)
            try:
                log_report(tracker, directory, ("events.jsonl",))
            except Exception as logging_error:
                print(f"MLflow indisponível para registar a falha: {logging_error}", file=sys.stderr)
            raise
        try:
            log_report(tracker, directory, ("events.jsonl",))
        except Exception as exc:
            print(f"Histórico guardado localmente. Falha a sincronizar o MLflow: {exc}", file=sys.stderr)
    return directory


def audited_report(directory, history):
    accepted = next((e for e in reversed(history) if e["step"] == "execucao"), None)
    path = directory / "relatorio.json"
    if not accepted or accepted["state"] != "avaliada" or not path.is_file():
        raise ValueError("A execução não tem uma avaliação concluída.")
    if sha256(path) != accepted["report_sha256"]:
        raise ValueError("O relatório mudou após a avaliação.")
    return read_json(path)


def publish_review(directory, state, event):
    tracking = directory / "tracking.json"
    if not tracking.is_file():
        return
    try:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=read_json(tracking)["uri"])
        client.log_artifact(directory.name, str(event), "historico")
        client.set_tag(directory.name, "viper.estado_revisao", state)
    except Exception as exc:
        print(f"Registo local concluído. Falha a sincronizar o MLflow: {exc}", file=sys.stderr)


def review(directory, author, reason, *, approve):
    with review_lock(directory):
        history = events(directory)
        report = audited_report(directory, history)
        if any(e["state"] in ("aprovada", "rejeitada") for e in history):
            raise ValueError("Já existe uma decisão para esta execução.")
        blockers = [] if author.strip() and reason.strip() else ["Indique autor e justificação."]
        if approve:
            blockers.extend(approval_reasons(report["evaluation"]["baseline_teste"]["metrics"],
                                             report["evaluation"]["candidato_teste"]["metrics"]))
            blockers.extend(threshold_reasons(report["config"], report["evaluation"]["candidato_teste"]["metrics"]))
        state = "recusada" if blockers else ("aprovada" if approve else "rejeitada")
        event_path = directory / f"revisao-{uuid4().hex}.json"
        decision = {"state": state, "author": author, "reason": reason, "blockers": blockers,
                    "run_id": directory.name, "timestamp": datetime.now(timezone.utc).isoformat(),
                    "weights_sha256": report["selected"]["sha256"], "report_sha256": sha256(directory / "relatorio.json")}
        write_json(event_path, decision)
        record(directory, "revisao", state, author=author, reason=reason, blockers=blockers,
               decision=event_path.name, sha256=sha256(event_path))
        publish_review(directory, state, event_path)
        if blockers:
            raise ValueError(" ".join(blockers))


def export(directory):
    with review_lock(directory):
        history = events(directory)
        report = audited_report(directory, history)
        approval = next((event for event in history if event["state"] == "aprovada"), None)
        if not approval:
            raise ValueError("A exportação exige uma decisão de aprovação.")
        event_path = directory / approval["decision"]
        if sha256(event_path) != approval["sha256"]:
            raise ValueError("O registo da aprovação foi alterado.")
        destination = directory / "exportacao"
        if destination.exists():
            raise ValueError(f"Já existe uma exportação verificada em {destination}.")
        selected = report["selected"]
        config = report["config"]
        root = Path(config["dataset_root"])
        try:
            if sha256(directory / report["manifest"]) != report["manifest_sha256"]:
                raise ValueError("Manifesto alterado.")
            manifest = load_manifest(directory / report["manifest"], root)
            weights = directory / selected["weights"]
            if sha256(weights) != selected["sha256"]:
                raise ValueError("Pesos aprovados alterados.")
            samples = [s for s in manifest["samples"] if s["split"] == "test"][:20]
            if len(samples) != 20:
                raise ValueError("São necessárias 20 imagens de teste para verificar a paridade ONNX.")
            model = detector(config, weights, selected["resolution"])
            with tempfile.TemporaryDirectory(prefix=".onnx-", dir=directory) as temp:
                staging = Path(temp) / "pacote"
                staging.mkdir()
                onnx = Path(model.export(staging))
                if onnx.parent != staging:
                    target = staging / "modelo.onnx"
                    shutil.copyfile(onnx, target)
                    onnx = target
                independent = OnnxDetector(onnx, resolution=selected["resolution"], baseline=False)
                for sample in samples:
                    image = root / sample["image"]
                    reference = model.predict(image, confidence=config["confidence"])
                    candidate = independent.predict(image, confidence=config["confidence"])
                    verify_detection_parity(reference, candidate, min_iou=0.99, max_confidence_delta=0.01)
                    if decisao_paragem(reference, config["roi"], config["confidence"]) != decisao_paragem(
                        candidate, config["roi"], config["confidence"]
                    ):
                        raise ValueError(f"A decisão ONNX divergiu: imagem {sample['id']}.")
                handoff = {
                    "run_id": directory.name, "model": onnx.name, "model_sha256": sha256(onnx),
                    "weights_sha256": selected["sha256"], "resolution": selected["resolution"],
                    "confidence": config["confidence"], "roi": config["roi"],
                    "labels": ["car", "pedestrian", "cyclist"], "box_format": "normalized_xyxy",
                    "input": {"shape": [1, 3, selected["resolution"], selected["resolution"]],
                              "dtype": "float32", "channels": "RGB", "scale": "1/255",
                              "resize": "bilinear letterbox centrada", "padding": 114},
                    "output": {"layout": "[1, 4+classes, N]", "boxes": "cxcywh em píxeis da entrada",
                               "nms_iou": 0.70, "max_detections": 300, "opset": 17},
                    "parity": {"ids": [s["id"] for s in samples], "min_iou": 0.99, "max_confidence_delta": 0.01},
                }
                consumer = staging / "viper_model.py"
                shutil.copyfile(Path(__file__).with_name(consumer.name), consumer)
                handoff["consumer_sha256"] = sha256(consumer)
                write_json(staging / "contrato.json", handoff)
                shutil.copyfile(directory / "relatorio.json", staging / "relatorio.json")
                shutil.copyfile(event_path, staging / "aprovacao.json")
                staging.rename(destination)
            record(directory, "exportacao", "exportada", **handoff)
            publish_review(directory, "exportada", destination / "contrato.json")
        except Exception as exc:
            record(directory, "exportacao", "falhada", error=str(exc))
            raise
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "pilot"):
        commands.add_parser(command).add_argument("config", type=Path)
    sub = commands.add_parser("zones")
    sub.add_argument("config", type=Path)
    sub.add_argument("zones", type=Path)
    for command in ("approve", "reject", "export", "history"):
        sub = commands.add_parser(command)
        sub.add_argument("directory", type=Path)
        if command in ("approve", "reject"):
            sub.add_argument("--autor", default="")
            sub.add_argument("--motivo", default="")
    args = parser.parse_args()
    try:
        if args.command in ("run", "pilot"):
            start(config_from(args.config), pilot=args.command == "pilot")
        elif args.command == "zones":
            path = compare_zones(config_from(args.config), load_zones(args.zones))
            print_zones(read_json(path))
            print(f"Resultado guardado em {path}")
        elif args.command in ("approve", "reject"):
            review(args.directory, args.autor, args.motivo, approve=args.command == "approve")
        elif args.command == "export":
            print(export(args.directory.resolve()))
        else:
            print(json.dumps(events(args.directory), ensure_ascii=False, indent=2))
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        parser.exit(1, f"VIPER: {exc}\n")


if __name__ == "__main__":
    main()
