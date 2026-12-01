import argparse
import csv
import hashlib
import json
import platform
import random
import statistics
import threading
import time
from importlib.metadata import version
from pathlib import Path

import fiftyone.zoo as foz
import psutil
import torch
from ultralytics import YOLO


def intersecao(a, b):
    """Área comum a duas caixas no formato [x1, y1, x2, y2]."""
    largura = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    altura = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return largura * altura


def area(caixa):
    return (caixa[2] - caixa[0]) * (caixa[3] - caixa[1])


def iou(a, b):
    comum = intersecao(a, b)
    uniao = area(a) + area(b) - comum
    return comum / uniao if uniao > 0 else 0.0


def ler_anotacoes(amostra):
    carros, carrinhas, ignorar = [], [], []
    grupos = {"Car": carros, "Van": carrinhas, "DontCare": ignorar}

    anotacoes = amostra["ground_truth"]
    if anotacoes is None:
        raise ValueError(f"Imagem sem campo de anotações: {amostra.filepath}")

    for obj in anotacoes.detections:
        if obj.label not in grupos:
            continue

        # O FiftyOne guarda [x, y, largura, altura] em coordenadas relativas.
        x, y, largura, altura = obj.bounding_box
        if not (0 <= x < x + largura <= 1.00001
                and 0 <= y < y + altura <= 1.00001):
            raise ValueError(f"Caixa inválida em {amostra.filepath}: {obj.bounding_box}")

        grupos[obj.label].append([x, y, x + largura, y + altura])

    return carros, carrinhas, ignorar


def avaliar(previsoes, carros, carrinhas, regioes_ignoradas):
    livres = set(range(len(carros)))
    vp = fp = ignoradas = 0

    # Primeiro associamos as previsões com maior confiança.
    for _, caixa in sorted(previsoes, key=lambda p: p[0], reverse=True):
        melhor = max(livres, key=lambda i: iou(caixa, carros[i]), default=None)
        if melhor is not None and iou(caixa, carros[melhor]) >= 0.50:
            vp += 1
            livres.remove(melhor)
        elif any(iou(caixa, carro) >= 0.50 for carro in carros):
            fp += 1  # Deteção duplicada de um automóvel já contado.
        elif any(iou(caixa, van) >= 0.50 for van in carrinhas):
            ignoradas += 1
        elif any(intersecao(caixa, r) > 0.50 * area(caixa)
                 for r in regioes_ignoradas):
            ignoradas += 1
        else:
            fp += 1

    return vp, fp, len(livres), ignoradas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagens", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pesos", default="dados/modelos/yolov8n.pt")
    parser.add_argument("--resolucao", type=int, default=640)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--saida", type=Path, default=Path("resultados/kitti"))
    parser.add_argument("--mlflow", action="store_true", help="Registar a avaliação no MLflow")
    parser.add_argument("--experimento", default="kitti-yolo")
    args = parser.parse_args()

    if args.device == "cuda:0" and not torch.cuda.is_available():
        parser.error("A GPU CUDA não está disponível neste ambiente.")

    if args.mlflow:
        import mlflow

        mlflow.set_experiment(args.experimento)
        with mlflow.start_run() as run:
            args.saida = args.saida / run.info.run_id
            print(f"MLflow run {run.info.run_id}")
            mlflow.log_params({
                "dataset": "KITTI train", "imagens": args.imagens, "seed": args.seed,
                "pesos": args.pesos, "resolucao": args.resolucao, "device": args.device,
                "confianca_minima": 0.25, "iou_correspondencia": 0.50, "batch": 1,
            })
            resumo = executar_avaliacao(args, parser)
            for nome in ("por_imagem.csv", "resumo.json"):
                mlflow.log_artifact(str(args.saida / nome))
            metricas = (
                "carros_anotados", "vp", "fp", "fn", "previsoes_ignoradas", "precisao",
                "recall", "tempo_medio_ms_por_imagem", "tempo_total_avaliacao_s",
                "pico_ram_processo_amostrado_mib", "pico_gpu_alocado_pytorch_mib",
            )
            mlflow.log_metrics({k: resumo[k] for k in metricas if resumo[k] is not None})
    else:
        executar_avaliacao(args, parser)


def executar_avaliacao(args, parser):
    dataset = foz.load_zoo_dataset("kitti", split="train")
    # Usar o nome da imagem permite repetir a seleção noutra máquina.
    caminhos = sorted(dataset.values("filepath"), key=lambda p: Path(p).name)
    if not 1 <= args.imagens <= len(caminhos):
        parser.error(f"--imagens deve estar entre 1 e {len(caminhos)}.")

    selecionadas = random.Random(args.seed).sample(caminhos, args.imagens)
    model = YOLO(args.pesos)
    classe_carro = next(i for i, nome in model.names.items() if nome == "car")
    gpu = args.device.startswith("cuda")

    def prever(caminho):
        return model.predict(
            source=caminho, classes=[classe_carro], conf=0.25,
            imgsz=args.resolucao, device=args.device, verbose=False,
        )[0]

    # Aquecimento fora da medição para separar o arranque do custo por imagem.
    prever(selecionadas[0])
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    processo = psutil.Process()
    pico_ram = [processo.memory_info().rss]
    terminar = threading.Event()

    def medir_ram():
        while not terminar.wait(0.02):
            pico_ram[0] = max(pico_ram[0], processo.memory_info().rss)

    monitor = threading.Thread(target=medir_ram, daemon=True)
    linhas = []
    monitor.start()
    inicio_total = time.perf_counter()
    try:
        for caminho in selecionadas:
            amostra = dataset[caminho]
            carros, vans, ignorar = ler_anotacoes(amostra)

            inicio = time.perf_counter()
            resultado = prever(caminho)
            caixas = resultado.boxes.xyxyn.cpu().tolist()
            confiancas = resultado.boxes.conf.cpu().tolist()
            if gpu:
                torch.cuda.synchronize()
            tempo_ms = (time.perf_counter() - inicio) * 1000

            vp, fp, fn, ignoradas = avaliar(zip(confiancas, caixas), carros, vans, ignorar)
            linhas.append({
                "imagem": Path(caminho).name,
                "carros_anotados": len(carros),
                "vp": vp, "fp": fp, "fn": fn, "ignoradas": ignoradas,
                "tempo_ms": round(tempo_ms, 3),
            })
    finally:
        duracao = time.perf_counter() - inicio_total
        terminar.set()
        monitor.join()

    vp, fp, fn = (sum(r[c] for r in linhas) for c in ("vp", "fp", "fn"))
    resumo = {
        "dataset": "KITTI train",
        "imagens": len(linhas),
        "seed": args.seed,
        "pesos": args.pesos,
        "resolucao": args.resolucao,
        "confianca_minima": 0.25,
        "iou_correspondencia": 0.50,
        "batch": 1,
        "device": args.device,
        "cpu": platform.processor(),
        "gpu": torch.cuda.get_device_name(0) if gpu else None,
        "versoes": {p: version(p) for p in ("ultralytics", "fiftyone", "torch", "psutil")},
        "carros_anotados": vp + fn,
        "vp": vp, "fp": fp, "fn": fn,
        "previsoes_ignoradas": sum(r["ignoradas"] for r in linhas),
        "precisao": vp / (vp + fp) if vp + fp else None,
        "recall": vp / (vp + fn) if vp + fn else None,
        "tempo_medio_ms_por_imagem": statistics.mean(r["tempo_ms"] for r in linhas),
        "tempo_total_avaliacao_s": duracao,
        "pico_ram_processo_amostrado_mib": pico_ram[0] / 1024**2,
        "pico_gpu_alocado_pytorch_mib": (
            torch.cuda.max_memory_allocated() / 1024**2 if gpu else None
        ),
    }
    if Path(args.pesos).is_file():
        resumo["pesos_sha256"] = hashlib.sha256(Path(args.pesos).read_bytes()).hexdigest()

    args.saida.mkdir(parents=True, exist_ok=True)
    with (args.saida / "por_imagem.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(linhas[0]))
        writer.writeheader()
        writer.writerows(linhas)

    texto = json.dumps(resumo, indent=2, ensure_ascii=False)
    (args.saida / "resumo.json").write_text(texto, encoding="utf-8")
    print(texto)
    return resumo


if __name__ == "__main__":
    main()
