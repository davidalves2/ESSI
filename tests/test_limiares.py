from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cenario import PEAO, DetetorFalso, criar_config, detetor_falso, ler_config
import viper


def detetor_mediano(adapter, pesos, **opcoes):
    """A baseline não vê nenhum peão; o candidato vê os das imagens com número par."""
    modelo = DetetorFalso(pesos, **opcoes)

    def predict(imagem, *, confidence):
        ve_o_peao = not opcoes["baseline"] and int(Path(imagem).stem) % 2 == 0
        return [{"label": "pedestrian", "box": PEAO, "confidence": 0.9}] if ve_o_peao else []

    modelo.predict = predict
    return modelo


class LimiarTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.raiz = Path(temp.name)

    def test_melhor_do_que_a_baseline_mas_abaixo_do_limiar_e_recusado(self):
        baseline = {"decisoes_em_falta": 0, "recall_peoes_roi": 0.4, "taxa_paragens_falhadas": 0.5}
        candidato = {"decisoes_em_falta": 0, "recall_peoes_roi": 0.6, "taxa_paragens_falhadas": 0.3}
        self.assertEqual(viper.approval_reasons(baseline, candidato), [])
        self.assertEqual(len(viper.threshold_reasons({"pedestrian_recall_threshold": 0.8}, candidato)), 1)
        self.assertEqual(viper.threshold_reasons({"pedestrian_recall_threshold": 0.6}, candidato), [])

    def test_configuracao_rejeita_limiar_invalido(self):
        ficheiro = criar_config(self.raiz)
        original = viper.read_json(ficheiro)
        for valor in (0, 1.5, -0.1, "0.8", True):
            with self.subTest(valor=valor):
                viper.write_json(ficheiro, {**original, "pedestrian_recall_threshold": valor})
                with self.assertRaisesRegex(ValueError, "pedestrian_recall_threshold"):
                    viper.config_from(ficheiro)

    @patch("viper.load_detector", side_effect=detetor_mediano)
    def test_revisao_recusa_e_regista_o_motivo(self, _):
        execucao = viper.start(ler_config(self.raiz, pedestrian_recall_threshold=0.8))
        relatorio = viper.audited_report(execucao, viper.events(execucao))
        self.assertEqual(len(relatorio["approval_blockers"]), 1)
        with self.assertRaisesRegex(ValueError, "abaixo do limiar 0.8"):
            viper.review(execucao, "Revisor", "Tentativa.", approve=True)
        ultimo = viper.events(execucao)[-1]
        self.assertEqual(ultimo["state"], "recusada")
        self.assertIn("abaixo do limiar 0.8", ultimo["blockers"][0])
        with self.assertRaisesRegex(ValueError, "exige.*aprovação"):
            viper.export(execucao)

    @patch("viper.load_detector", side_effect=detetor_mediano)
    def test_revisao_aprova_quando_cumpre_o_limiar(self, _):
        execucao = viper.start(ler_config(self.raiz, pedestrian_recall_threshold=0.5))
        viper.review(execucao, "Revisor", "Cumpre o limiar.", approve=True)
        self.assertEqual(viper.events(execucao)[-1]["state"], "aprovada")

    @patch("viper.load_detector", side_effect=detetor_falso)
    def test_sem_limiar_avalia_mas_nao_aprova(self, _):
        execucao = viper.start(ler_config(self.raiz))
        self.assertTrue((execucao / "relatorio.json").is_file())
        with self.assertRaisesRegex(ValueError, "Defina pedestrian_recall_threshold"):
            viper.review(execucao, "Revisor", "Tentativa.", approve=True)


if __name__ == "__main__":
    unittest.main()
