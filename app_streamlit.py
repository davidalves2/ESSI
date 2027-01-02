"""Aplicação Streamlit local para inferência baseline e inspeção de execuções VIPER."""

from io import BytesIO
import json
from pathlib import Path
import tempfile
import time
from datetime import datetime, timezone
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont

from viper import audited_report, config_from, events, read_json, record, write_json
from viper_metrics import decisao_paragem, validar_roi
from viper_model import load_detector


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
LABEL_COLORS = {
    "car": (45, 170, 80),
    "pedestrian": (245, 90, 60),
    "cyclist": (70, 130, 230),
}


def decode_uploaded_image(content):
    """Descodifica uma imagem carregada e devolve pixels RGB."""
    try:
        with Image.open(BytesIO(content)) as source:
            source.load()
            return source.convert("RGB")
    except (OSError, ValueError) as error:
        raise ValueError("O ficheiro carregado não é uma imagem válida.") from error


def predict_uploaded_image(model, content, filename, *, confidence):
    """Executa o detetor existente num ficheiro temporário removido após a inferência."""
    suffix = Path(filename).suffix.lower()
    if suffix not in IMAGE_SUFFIXES:
        raise ValueError("Use uma imagem PNG, JPG ou JPEG.")
    if not content:
        raise ValueError("A imagem carregada está vazia.")
    with tempfile.TemporaryDirectory(prefix="viper-streamlit-") as temporary:
        image_path = Path(temporary) / f"imagem{suffix}"
        image_path.write_bytes(content)
        return model.predict(image_path, confidence=confidence)


def decision_label(detections, roi, confidence):
    decision = decisao_paragem(detections, roi, confidence)
    if decision is None:
        return "NO DECISION"
    return "STOP" if decision else "NO-STOP"


def run_local_inference(output_dir, model, content, filename, roi, confidence, *, model_loader=None):
    """Run one local inference and persist its result and journal events."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    run_directory = root / f"inference-{uuid4().hex}"
    run_directory.mkdir()
    record(
        run_directory, "inferencia", "iniciada",
        image_filename=filename, confidence_threshold=confidence,
    )

    operation_started = time.perf_counter()
    inference_started = None
    try:
        if model_loader is not None:
            model = model_loader()
        if model is None:
            raise ValueError("O detetor baseline não foi carregado.")
        image = decode_uploaded_image(content)
        inference_started = time.perf_counter()
        detections = predict_uploaded_image(
            model, content, filename, confidence=confidence,
        )
        latency_ms = (time.perf_counter() - inference_started) * 1000
        decision = decisao_paragem(detections, roi, confidence)
        saved_detections = None if detections is None else [
            {
                "label": detection["label"],
                "box": list(detection["box"]),
                "confidence": float(detection["confidence"]),
            }
            for detection in detections
        ]
        result = {
            "schema": 1,
            "run_id": run_directory.name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "image_filename": filename,
            "image_width": image.width,
            "image_height": image.height,
            "detection_count": None if detections is None else len(detections),
            "detections": saved_detections,
            "stop_decision": (
                "STOP" if decision is True else "NO-STOP" if decision is False else None
            ),
            "confidence_threshold": confidence,
            "latency_ms": latency_ms,
        }
        write_json(run_directory / "resultado.json", result)
        event_detections = None if saved_detections is None else [
            {"label": detection["label"], "confidence": detection["confidence"]}
            for detection in saved_detections
        ]
        record(
            run_directory, "inferencia", "concluida",
            image_filename=filename,
            image_dimensions={"width": image.width, "height": image.height},
            detection_count=result["detection_count"],
            detections=event_detections,
            stop_decision=result["stop_decision"],
            confidence_threshold=confidence,
            latency_ms=latency_ms,
            result_file="resultado.json",
        )
    except Exception as error:
        elapsed_ms = (time.perf_counter() - operation_started) * 1000
        latency_ms = (
            None if inference_started is None
            else (time.perf_counter() - inference_started) * 1000
        )
        try:
            record(
                run_directory, "inferencia", "falhada",
                image_filename=filename,
                confidence_threshold=confidence,
                latency_ms=latency_ms,
                elapsed_ms=elapsed_ms,
                error=f"{type(error).__name__}: {error}",
            )
            record(
                run_directory, "monitorizacao", "investigar",
                reason="Falha de inferência",
                error=f"{type(error).__name__}: {error}",
            )
        except Exception as journal_error:
            raise RuntimeError(
                f"Inference failed ({error}); failed to record its failure event: {journal_error}"
            ) from error
        raise

    if decision is None:
        record(
            run_directory, "monitorizacao", "investigar",
            reason="Decisão STOP/NO-STOP em falta",
            image_filename=filename,
        )
    return {
        "run_id": run_directory.name,
        "directory": run_directory,
        "image": image,
        "result": result,
    }


def render_detections(image, detections, roi):
    """Desenha a ROI e caixas normalizadas sobre uma cópia da imagem."""
    polygon = validar_roi(roi)
    width, height = image.size
    points = [(round(x * (width - 1)), round(y * (height - 1))) for x, y in polygon]
    output = image.convert("RGBA")
    overlay = Image.new("RGBA", output.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    overlay_draw.polygon(points, fill=(0, 150, 255, 48))
    line_width = max(2, round(min(width, height) / 250))
    overlay_draw.line(points + [points[0]], fill=(0, 150, 255, 255), width=line_width)
    output = Image.alpha_composite(output, overlay).convert("RGB")
    draw = ImageDraw.Draw(output)
    font = ImageFont.load_default()

    for detection in detections or ():
        x1, y1, x2, y2 = detection["box"]
        left, top, right, bottom = (
            round(max(0, min(1, x1)) * (width - 1)),
            round(max(0, min(1, y1)) * (height - 1)),
            round(max(0, min(1, x2)) * (width - 1)),
            round(max(0, min(1, y2)) * (height - 1)),
        )
        color = LABEL_COLORS.get(detection["label"], (255, 200, 0))
        draw.rectangle((left, top, right, bottom), outline=color, width=line_width)
        label = f"{detection['label']} {detection['confidence']:.2f}"
        text_bounds = draw.textbbox((0, 0), label, font=font)
        text_height = text_bounds[3] - text_bounds[1]
        text_top = max(0, top - text_height - 4)
        draw.rectangle((left, text_top, left + (text_bounds[2] - text_bounds[0]) + 4,
                        text_top + text_height + 4), fill=color)
        draw.text((left + 2, text_top + 2), label, fill=(255, 255, 255), font=font)
    return output


def load_local_runs(output_dir):
    """Lê execuções locais com diário VIPER, incluindo execuções sem relatório final."""
    root = Path(output_dir)
    if not root.exists():
        return []
    if not root.is_dir():
        raise ValueError(f"O caminho de execuções não é uma pasta: {root}")

    runs = []
    for directory in root.iterdir():
        event_path = directory / "events.jsonl"
        if not directory.is_dir() or not event_path.is_file():
            continue
        try:
            history = events(directory)
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Diário inválido em {event_path}: {error}") from error
        report_path = directory / "relatorio.json"
        report = audited_report(directory, history) if report_path.is_file() else None
        history.sort(key=lambda event: event.get("timestamp", ""), reverse=True)
        result_path = directory / "resultado.json"
        try:
            result = read_json(result_path) if result_path.is_file() else None
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Resultado de inferência inválido em {result_path}: {error}") from error
        if result is not None and not isinstance(result, dict):
            raise ValueError(f"Resultado de inferência inválido em {result_path}: esperava um objeto JSON.")
        runs.append({
            "id": directory.name,
            "path": directory,
            "events": history,
            "latest": history[0] if history else None,
            "report": report,
            "result": result,
        })
    runs.sort(
        key=lambda run: (run["latest"] or {}).get("timestamp", ""),
        reverse=True,
    )
    return runs


def _run_summary(run):
    report = run["report"] or {}
    result = run["result"] or {}
    selected = report.get("selected") or {}
    latest = run["latest"] or {}
    inference_event = next(
        (event for event in run["events"] if event.get("step") == "inferencia"),
        None,
    )
    run_state = latest.get("state", "unknown")
    if inference_event and inference_event.get("state") == "falhada":
        run_state = "falhada"
    return {
        "run_id": run["id"],
        "timestamp": (
            result.get("timestamp")
            or (inference_event or {}).get("timestamp")
            or latest.get("timestamp")
        ),
        "image_filename": (
            result.get("image_filename")
            or (inference_event or {}).get("image_filename")
        ),
        "stop_decision": (
            "NO DECISION" if result.get("stop_decision") is None and result
            else result.get("stop_decision", (inference_event or {}).get("stop_decision"))
        ),
        "detection_count": result.get(
            "detection_count", (inference_event or {}).get("detection_count")
        ),
        "inference_latency_ms": result.get(
            "latency_ms", (inference_event or {}).get("latency_ms")
        ),
        "state": run_state,
        "last_step": latest.get("step", ""),
        "resolution": selected.get("resolution"),
        "test_recall_peoes_roi": (
            report.get("evaluation", {})
            .get("candidato_teste", {})
            .get("metrics", {})
            .get("recall_peoes_roi")
        ),
    }


def main():
    import streamlit as st

    st.set_page_config(page_title="VIPER local", layout="wide")
    st.title("VIPER — inferência e monitorização local")
    st.caption("Inferência com a baseline configurada; sem treino ou envio de imagens para serviços externos.")

    sample_config = Path("viper.exemplo.json")
    default_config = Path("viper.local.json") if Path("viper.local.json").is_file() else sample_config
    with st.sidebar:
        st.header("Configuração")
        config_name = st.text_input("Ficheiro de configuração", str(default_config))

    try:
        config = config_from(Path(config_name))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        st.error(f"Não foi possível carregar a configuração: {error}")
        return

    @st.cache_resource(show_spinner=False)
    def cached_detector(adapter, weights, resolution, device):
        return load_detector(
            adapter, weights, baseline=True, resolution=resolution, device=device,
        )

    inference_tab, runs_tab = st.tabs(["Inferência baseline", "Execuções e eventos"])
    with inference_tab:
        confidence = st.slider(
            "Confiança operacional", min_value=0.0, max_value=1.0,
            value=float(config["confidence"]), step=0.01,
        )
        uploaded = st.file_uploader("Escolha uma imagem", type=["png", "jpg", "jpeg"])
        if uploaded is not None and st.button("Executar inferência", type="primary"):
            try:
                with st.spinner("A carregar a baseline e a executar a inferência..."):
                    inference = run_local_inference(
                        config["output"], None, uploaded.getvalue(), uploaded.name,
                        config["roi"], confidence,
                        model_loader=lambda: cached_detector(
                            config["adapter"], config["weights"],
                            config["resolutions"][0], config["device"],
                        ),
                    )
                st.session_state["viper_latest_inference"] = inference
            except (OSError, ValueError, ImportError, RuntimeError) as error:
                st.error(f"A inferência falhou. O evento foi registado quando possível: {error}")

        inference = st.session_state.get("viper_latest_inference")
        if inference is not None:
            result = inference["result"]
            detections = result["detections"]
            decision = result["stop_decision"] or "NO DECISION"
            try:
                st.subheader(f"Decisão: {decision}")
                st.caption(f"Run local: {inference['run_id']}")
                st.image(render_detections(inference["image"], detections, config["roi"]),
                         caption="Azul: zona de paragem; caixas: deteções baseline.")
                st.write(f"Deteções: {result['detection_count']}")
                if detections:
                    st.dataframe(detections, use_container_width=True, hide_index=True)
                st.caption(f"Latência: {result['latency_ms']:.2f} ms")
            except (OSError, ValueError, ImportError, RuntimeError) as error:
                st.error(f"Não foi possível apresentar o resultado da inferência: {error}")

    with runs_tab:
        output_dir = st.text_input("Pasta de execuções VIPER", config["output"])
        try:
            runs = load_local_runs(output_dir)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            st.error(f"Não foi possível ler as execuções: {error}")
            runs = []
        if not runs:
            st.info("Ainda não existem diários de execução nesta pasta.")
        else:
            st.dataframe([_run_summary(run) for run in runs],
                         use_container_width=True, hide_index=True)
            selected_id = st.selectbox("Inspecionar execução", [run["id"] for run in runs])
            selected_run = next(run for run in runs if run["id"] == selected_id)
            report = selected_run["report"]
            inference_result = selected_run["result"]
            if inference_result:
                st.subheader("Resultado da inferência")
                st.json(inference_result)
            if report and report.get("evaluation"):
                evaluation_name = st.selectbox(
                    "Avaliação", list(report["evaluation"]),
                    index=(list(report["evaluation"]).index("candidato_teste")
                           if "candidato_teste" in report["evaluation"] else 0),
                )
                metrics = report["evaluation"][evaluation_name].get("metrics", {})
                st.subheader(f"Métricas: {evaluation_name}")
                st.json(metrics)
            monitoring = [
                event for event in selected_run["events"]
                if event.get("state") == "investigar"
            ]
            st.subheader("Eventos de monitorização")
            if monitoring:
                st.dataframe(
                    [{key: event.get(key) for key in
                      ("timestamp", "step", "reason", "value", "reference", "count")}
                     for event in monitoring],
                    use_container_width=True, hide_index=True,
                )
            else:
                st.info("Não há eventos com estado «investigar» nesta execução.")
            with st.expander("Diário completo"):
                st.json(selected_run["events"])


if __name__ == "__main__":
    main()
