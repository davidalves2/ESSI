from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cenario import detetor_falso, ler_config
import viper


# Os tempos e a memória dependem da carga do computador e variam sempre.
VARIAVEIS = {"latencia_media_ms", "tempo_avaliacao_s", "latencia_ms"}


def sem_tempos(valores):
    return {chave: valor for chave, valor in valores.items() if chave not in VARIAVEIS}


def resultado(execucao):
    """Tudo o que tem de ser igual entre duas execuções com a mesma configuração e seed."""
    relatorio = viper.audited_report(execucao, viper.events(execucao))
    return {
        "dados": relatorio["manifest_sha256"],
        "pesos": [treino["sha256"] for treino in relatorio["training"]],
        "selecionado": relatorio["selected"]["sha256"],
        "metricas": {nome: sem_tempos(a["metrics"]) for nome, a in relatorio["evaluation"].items()},
        "por_imagem": {nome: [sem_tempos(linha) for linha in viper.read_json(execucao / a["details"])]
                       for nome, a in relatorio["evaluation"].items()},
        "bloqueios": relatorio["approval_blockers"],
    }


@patch("viper.load_detector", side_effect=detetor_falso)
class RepeticaoTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.config = ler_config(Path(temp.name))

    def test_mesma_seed_da_o_mesmo_resultado(self, _):
        primeira, segunda = viper.start(self.config), viper.start(self.config)
        self.assertNotEqual(primeira, segunda)
        self.assertEqual(resultado(primeira), resultado(segunda))

    def test_seed_diferente_muda_o_resultado(self, _):
        """Garante que o teste anterior deteta diferenças, e não passa sempre."""
        primeira = resultado(viper.start(self.config))
        outra = resultado(viper.start({**self.config, "seed": 7}))
        self.assertNotEqual(primeira["pesos"], outra["pesos"])
        self.assertNotEqual(primeira["metricas"], outra["metricas"])


if __name__ == "__main__":
    unittest.main()
