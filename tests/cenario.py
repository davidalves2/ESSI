"""Dados sintéticos e modelo a fingir partilhados pelos testes de aprovação, repetição e zonas."""

import hashlib
import json
from pathlib import Path
import random

from PIL import Image

import viper


PEAO = [0.25, 0.25, 0.75, 0.75]


class DetetorFalso:
    """As previsões dependem dos pesos (e, por isso, da seed do treino) e da imagem."""

    def __init__(self, pesos, *, baseline, resolution, device):
        self.pesos = Path(pesos)
        self.resolucao = resolution
        self.epoch_seconds = [0.01]

    def train(self, dados, diretorio, *, seed, **opcoes):
        diretorio.mkdir()
        destino = diretorio / "checkpoint.pt"
        destino.write_text(f"seed={seed} resolucao={self.resolucao}", encoding="utf-8")
        return destino

    def predict(self, imagem, *, confidence):
        origem = self.pesos.read_bytes() + Path(imagem).name.encode()
        sorteio = random.Random(hashlib.sha256(origem).digest())
        return [{"label": "pedestrian", "box": PEAO, "confidence": sorteio.random()}]


def detetor_falso(adapter, pesos, **opcoes):
    return DetetorFalso(pesos, **opcoes)


def criar_config(raiz, **campos):
    """Cria 100 imagens de 5 trajetos, cada uma com um peão, e devolve o ficheiro de configuração."""
    (raiz / "data").mkdir()
    (raiz / "labels").mkdir()
    trajetos = ["id,drive"]
    for numero in range(100):
        nome = f"{numero:06}"
        trajetos.append(f"{nome},2011_09_26_drive_{numero // 20:04}_sync")
        Image.new("RGB", (64, 64)).save(raiz / "data" / f"{nome}.png")
        (raiz / "labels" / f"{nome}.txt").write_text(
            "Pedestrian 0 0 0 16 16 48 48 0 0 0 0 0 0 0\n", encoding="utf-8",
        )
    (raiz / "drive.csv").write_text("\n".join(trajetos), encoding="utf-8")
    (raiz / "base.pt").write_text("pesos de partida", encoding="utf-8")
    ficheiro = raiz / "config.json"
    ficheiro.write_text(json.dumps({
        "dataset_root": ".", "drive_mapping": "drive.csv", "weights": "base.pt", "mlflow": False,
        "roi": [[0, 0], [1, 0], [1, 1], [0, 1]], "resolutions": [64, 32], **campos,
    }), encoding="utf-8")
    return ficheiro


def ler_config(raiz, **campos):
    return viper.config_from(criar_config(raiz, **campos))
