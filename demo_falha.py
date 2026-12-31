import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys

from PIL import Image, ImageEnhance, ImageFilter

import viper
from viper_data import load_manifest

BRILHO = 0.15 
DESFOQUE = 4.0  


class DetetorSintetico:
    """Marca como peão a zona clara da imagem. Entra na pipeline pelo campo adapter."""

    def __init__(self, weights, *, baseline, resolution, device):
        self.epoch_seconds = [0.0]

    def train(self, data_yaml, output_dir, **options):
        Path(output_dir).mkdir(parents=True)
        pesos = Path(output_dir) / "sintetico.pt"
        pesos.write_text("pesos sintéticos ajustados", encoding="utf-8")
        return pesos

    def predict(self, image, *, confidence):
        with Image.open(image) as origem:
            cinza = origem.convert("L")
        caixa = cinza.point(lambda valor: 255 if valor > 128 else 0).getbbox()
        if caixa is None:
            return []
        x1, y1, x2, y2 = caixa
        largura, altura = cinza.size
        return [{"label": "pedestrian", "confidence": 0.9,
                 "box": [x1 / largura, y1 / altura, x2 / largura, y2 / altura]}]


def execucao_sintetica(pasta):
    """Cria 100 imagens de 5 trajetos e corre a pipeline completa sobre elas."""
    dados = pasta / "dados-sinteticos"
    (dados / "data").mkdir(parents=True)
    (dados / "labels").mkdir()
    trajetos = ["id,drive"]
    for indice in range(100):
        nome = f"{indice:06d}"
        trajetos.append(f"{nome},2011_09_26_drive_{indice // 20:04d}_sync")
        imagem = Image.new("RGB", (64, 64), (40, 40, 40))
        anotacao = ""
        if indice % 4: 
            imagem.paste((230, 230, 230), (16, 16, 48, 48))
            anotacao = "Pedestrian 0 0 0 16 16 48 48 0 0 0 0 0 0 0\n"
        imagem.save(dados / "data" / f"{nome}.png")
        (dados / "labels" / f"{nome}.txt").write_text(anotacao, encoding="utf-8")
    (dados / "trajetos.csv").write_text("\n".join(trajetos) + "\n", encoding="utf-8")
    (dados / "base.pt").write_text("pesos sintéticos", encoding="utf-8")
    config = dados / "config.json"
    viper.write_json(config, {
        "dataset_root": ".", "drive_mapping": "trajetos.csv", "weights": "base.pt",
        "output": "../execucao-base", "adapter": "demo_falha:DetetorSintetico",
        "resolutions": [64, 32], "roi": [[0, 0], [1, 0], [1, 1], [0, 1]], "mlflow": False,
    })
    return viper.start(viper.config_from(config))


def copiar(origem, destino, amostras):
    for amostra in amostras:
        for campo in ("image", "annotation"):
            alvo = destino / amostra[campo]
            alvo.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origem / amostra[campo], alvo)


def avaliar_copia(base, pasta, dados, nome):
    """Reavalia o modelo selecionado e aplica a monitorização do VIPER."""
    relatorio = base["relatorio"]
    escolhido = relatorio["selected"]
    modelo = viper.detector(relatorio["config"], base["run"] / escolhido["weights"], escolhido["resolution"])
    resultado = viper.evaluate_set(modelo, base["manifesto"], dados, "test", relatorio["config"])
    metricas = viper.save_evaluation(pasta, nome, resultado, None)["metrics"]
    viper.record(pasta, nome, "avaliado", metrics=f"{nome}.metricas.json")
    viper.monitor(pasta, nome, metricas, reference_recall=base["referencia"]["recall_peoes_roi"])
    return metricas


def ficheiro_adulterado(base, pasta):
    """Uma anotação é alterada entre o registo do manifesto e o treino."""
    dados = pasta / "cenario-1-dados"
    amostras = [a for conjunto in ("train", "val", "test")
                for a in [x for x in base["manifesto"]["samples"] if x["split"] == conjunto][:10]]
    copiar(base["dados"], dados, amostras)
    linhas = ["id,drive", *(f"{a['id']},{a['drive']}" for a in amostras)]
    (dados / "trajetos.csv").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    config = {**base["relatorio"]["config"], "dataset_root": str(dados),
              "drive_mapping": str(dados / "trajetos.csv"),
              "weights": str(base["run"] / "pesos-iniciais.pt"),
              "output": str(pasta / "cenario-1-execucao"), "limit": None, "mlflow": False}
    alvo = dados / amostras[0]["annotation"]
    original = alvo.read_bytes()
    preparar = viper.prepare_dataset

    def preparar_e_adulterar(raiz, mapeamento, saida, *opcoes):
        manifesto = preparar(raiz, mapeamento, saida, *opcoes)
        viper.record(saida.parent, "demonstracao", "simulada",
                     description=f"Anotação alterada depois do registo: {alvo.name}")
        alvo.write_bytes(original + b"\n")
        return manifesto

    viper.prepare_dataset = preparar_e_adulterar
    erro = None
    try:
        viper.start(config)
    except ValueError as excecao:
        erro = str(excecao)
    finally:
        viper.prepare_dataset = preparar

    execucao, = Path(config["output"]).iterdir()
    historico = viper.events(execucao)
    bloqueou = (erro is not None and "SHA-256" in erro and alvo.name in erro
                and historico[-1]["state"] == "falhada"
                and not any(e["step"] == "treino" for e in historico)
                and not (execucao / "relatorio.json").exists())
    alvo.write_bytes(original)
    load_manifest(execucao / "dados/manifest.json", dados)
    viper.record(execucao, "demonstracao", "corrigida", description="Ficheiro reposto; hashes verificados")
    return {"cenario": "1. Ficheiro adulterado depois do registo",
            "esperado": "a execução para antes do treino e fica falhada",
            "obtido": f"estado {historico[-1]['state']}; {erro}", "cumprido": bloqueou,
            "resposta": "repor o ficheiro e lançar uma execução nova", "eventos": execucao}


def imagens_degradadas(base, pasta):
    """As imagens abrem sem erro, mas estão escuras e desfocadas."""
    destino = pasta / "cenario-2"
    destino.mkdir()
    viper.record(destino, "demonstracao", "simulada",
                 description=f"Imagens de teste com brilho {BRILHO:g} e desfoque {DESFOQUE:g} px")
    dados = destino / "dados"
    copiar(base["dados"], dados, base["teste"])
    for amostra in base["teste"]:
        caminho = dados / amostra["image"]
        with Image.open(caminho) as origem:
            imagem = origem.convert("RGB")
        imagem = ImageEnhance.Brightness(imagem).enhance(BRILHO).filter(ImageFilter.GaussianBlur(DESFOQUE))
        imagem.save(caminho)
    metricas = avaliar_copia(base, destino, dados, "imagens_degradadas")
    avisos = [e for e in viper.events(destino) if e["state"] == "investigar" and "Recall" in e["reason"]]
    antes, depois = base["referencia"]["recall_peoes_roi"], metricas["recall_peoes_roi"]
    if antes is None:
        obtido = "sem peões na região de interesse do teste: não é possível medir o recall"
    else:
        obtido = f"recall de peões na ROI de {antes:.2f} para {depois:.2f}, {len(avisos)} alerta(s)"
    return {"cenario": "2. Imagens degradadas (escuras e desfocadas)",
            "esperado": "evento investigar pela descida do recall de peões na ROI",
            "obtido": obtido, "cumprido": bool(avisos),
            "resposta": "manter o último modelo aprovado e acrescentar imagens destas condições ao corpus",
            "eventos": destino}


def demonstrar(pasta, run=None):
    pasta = Path(pasta).resolve()
    pasta.mkdir(parents=True)
    run = Path(run).resolve() if run else execucao_sintetica(pasta)
    relatorio = viper.audited_report(run, viper.events(run))
    dados = Path(relatorio["config"]["dataset_root"])
    manifesto = load_manifest(run / relatorio["manifest"], dados)
    base = {"run": run, "relatorio": relatorio, "dados": dados, "manifesto": manifesto,
            "teste": [a for a in manifesto["samples"] if a["split"] == "test"],
            "referencia": relatorio["evaluation"]["candidato_teste"]["metrics"]}
    resultados = [ficheiro_adulterado(base, pasta), imagens_degradadas(base, pasta)]
    for resultado in resultados:
        resultado["eventos"] = str(resultado["eventos"] / "events.jsonl")
    viper.write_json(pasta / "resumo.json", {"simulado": True, "execucao_base": str(run), "cenarios": resultados})
    return resultados


def main():
    for saida in (sys.stdout, sys.stderr): 
        saida.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Demonstração controlada (simulada) de falhas do VIPER.")
    parser.add_argument("--run", type=Path, help="Execução VIPER avaliada; por omissão usa dados sintéticos.")
    parser.add_argument("--saida", type=Path, help="Pasta nova para os resultados.")
    args = parser.parse_args()
    saida = args.saida or Path("resultados/demo-falha") / datetime.now().strftime("%Y%m%d-%H%M%S")
    try:
        resultados = demonstrar(saida, args.run)
    except (ValueError, OSError) as erro:
        parser.exit(2, f"Demonstração: {erro}\n")
    print("\n=== Demonstração de falhas (SIMULADA) ===")
    for resultado in resultados:
        print(f"\n[{'OK' if resultado['cumprido'] else 'NÃO CUMPRIDO'}] {resultado['cenario']}")
        for campo in ("esperado", "obtido", "resposta"):
            print(f"  {campo + ':':<10} {resultado[campo]}")
        print("  registo:")
        for linha in Path(resultado["eventos"]).read_text(encoding="utf-8").splitlines():
            evento = json.loads(linha)
            if evento["state"] in ("simulada", "falhada", "investigar", "corrigida"):
                extra = evento.get("error") or evento.get("reason") or evento.get("description")
                print(f"    {evento['timestamp'][:19]}  {evento['step']} / {evento['state']}: {extra}")
    print(f"\nEvidência: {saida.resolve()}")
    sys.exit(0 if all(r["cumprido"] for r in resultados) else 1)


if __name__ == "__main__":
    main()
