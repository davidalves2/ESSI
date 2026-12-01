import argparse
import csv
import hashlib
import json
from pathlib import Path


def prova_visual(fo):
    import fiftyone.zoo as foz
    from ultralytics import YOLO

    dataset = foz.load_zoo_dataset("kitti", split="train")
    dataset.persistent = True
    campo = "yolo_predictions"
    pendentes = dataset
    if campo in dataset.get_field_schema():
        pendentes = dataset.exists(campo, bool=False)

    if len(pendentes):
        model = YOLO("dados/modelos/yolov8n.pt")
        pendentes.apply_model(model, label_field=campo, confidence_thresh=0.15)
    else:
        print("A reutilizar as previsões guardadas no KITTI.")

    return dataset


def inspecao_prova(fo, directory):
    import fiftyone.zoo as foz
    from ultralytics import YOLO

    resumo = json.loads((directory / "resumo.json").read_text(encoding="utf-8"))
    with (directory / "por_imagem.csv").open(encoding="utf-8", newline="") as ficheiro:
        linhas = list(csv.DictReader(ficheiro))
    nomes = [linha["imagem"] for linha in linhas]
    if not nomes or len(nomes) != resumo["imagens"] or len(set(nomes)) != len(nomes):
        raise ValueError("O CSV e o resumo da prova não identificam o mesmo número de imagens únicas.")

    origem = foz.load_zoo_dataset("kitti", split="train")
    ids, caminhos = origem.values(["id", "filepath"])
    ids_por_nome = {Path(caminho).name: id_amostra for id_amostra, caminho in zip(ids, caminhos)}
    em_falta = [nome for nome in nomes if nome not in ids_por_nome]
    if em_falta:
        raise ValueError(f"Imagens da prova em falta no KITTI: {', '.join(em_falta[:5])}.")

    pesos = Path(resumo["pesos"])
    hash_esperado = resumo.get("pesos_sha256")
    if hash_esperado and (not pesos.is_file() or hashlib.sha256(pesos.read_bytes()).hexdigest() != hash_esperado):
        raise ValueError(f"Os pesos originais da prova estão em falta ou foram alterados: {pesos}.")
    modelo = YOLO(str(pesos))
    classe_carro = next(i for i, nome in modelo.names.items() if nome == "car")

    amostras = []
    vista = origem.select([ids_por_nome[nome] for nome in nomes], ordered=True)
    for original, linha in zip(vista, linhas):
        resultado = modelo.predict(
            source=original.filepath, classes=[classe_carro], conf=resumo["confianca_minima"],
            imgsz=resumo["resolucao"], device=resumo["device"], verbose=False,
        )[0]
        caixas = resultado.boxes.xyxyn.cpu().tolist()
        confiancas = resultado.boxes.conf.cpu().tolist()
        amostra = fo.Sample(filepath=original.filepath)
        amostra["ground_truth"] = original["ground_truth"].copy()
        amostra["yolo_predictions"] = fo.Detections(detections=[
            fo.Detection(label="car", bounding_box=[x1, y1, x2 - x1, y2 - y1], confidence=confianca)
            for (x1, y1, x2, y2), confianca in zip(caixas, confiancas)
        ])
        for campo in ("carros_anotados", "vp", "fp", "fn", "ignoradas"):
            amostra[campo] = int(linha[campo])
        amostra["tempo_ms"] = float(linha["tempo_ms"])
        amostras.append(amostra)

    dataset = fo.Dataset()
    dataset.add_samples(amostras)
    return dataset


def inspecao_viper(fo, directory, evaluation, limit):
    from viper import audited_report, events, read_json, sha256

    report = audited_report(directory, events(directory))
    evaluation = report["evaluation"].get(evaluation)
    if evaluation is None:
        raise ValueError("Avaliação desconhecida. Consulte a chave evaluation de relatorio.json.")
    manifest_path = directory / report["manifest"]
    details = directory / evaluation["details"]
    if sha256(details) != evaluation["details_sha256"] or sha256(manifest_path) != report["manifest_sha256"]:
        raise ValueError("O manifesto ou os resultados por imagem foram alterados.")
    images = {sample["id"]: sample["image"] for sample in read_json(manifest_path)["samples"]}
    config = report["config"]
    rows = read_json(details)

    def prioritize(row):
        lost_stop = row["decisao_referencia"] and row["decisao_prevista"] is False
        return (row["decisao_prevista"] is None, lost_stop, row["classes"]["pedestrian"]["fn"])

    def boxes(records, *, prediction=False):
        detections = []
        for record in records or []:
            x1, y1, x2, y2 = record["box"]
            score = record.get("confidence")
            if prediction and score < config["confidence"]:
                continue
            detections.append(fo.Detection(
                label=record["label"], bounding_box=[x1, y1, x2 - x1, y2 - y1], confidence=score,
            ))
        return fo.Detections(detections=detections)

    labels = {True: "parar", False: "não parar", None: "em falta"}
    dataset = fo.Dataset()
    samples = []
    for row in sorted(rows, key=prioritize, reverse=True)[:limit]:
        image = Path(config["dataset_root"]) / images[row["id"]]
        if not image.is_file():
            continue
        sample = fo.Sample(filepath=str(image))
        sample["id_kitti"] = row["id"]
        sample["anotacoes"] = boxes(row["deteccoes"])
        sample["previsoes"] = boxes(row["previsoes"], prediction=True)
        sample["roi"] = fo.Polylines(polylines=[
            fo.Polyline(label="Região de interesse", points=[config["roi"]], closed=True, filled=False),
        ])
        sample["referencia"] = labels[row["decisao_referencia"]]
        sample["decisao"] = labels[row["decisao_prevista"]]
        sample["peoes_em_falta"] = row["classes"]["pedestrian"]["fn"]
        samples.append(sample)
    if not samples:
        raise ValueError("Nenhuma imagem da avaliação está disponível para inspeção.")
    dataset.add_samples(samples)
    return dataset


def main():
    parser = argparse.ArgumentParser(description="Inspeção local de deteções KITTI.")
    origem = parser.add_mutually_exclusive_group()
    origem.add_argument("--run", type=Path)
    origem.add_argument("--prova", type=Path, metavar="PASTA",
                        help="Pasta da prova com resumo.json e por_imagem.csv.")
    parser.add_argument("--avaliacao", default="candidato_teste")
    parser.add_argument("--limite", type=int, default=100)
    args = parser.parse_args()
    if args.limite < 1:
        parser.error("--limite deve ser positivo.")

    import fiftyone as fo

    if args.prova is not None:
        dataset = inspecao_prova(fo, args.prova)
    elif args.run is not None:
        dataset = inspecao_viper(fo, args.run, args.avaliacao, args.limite)
    else:
        dataset = prova_visual(fo)
    fo.launch_app(dataset, address="127.0.0.1").wait()


if __name__ == "__main__":
    main()
