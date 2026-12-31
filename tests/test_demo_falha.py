from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import demo_falha
import viper


class DemoFalhaTest(unittest.TestCase):
    def test_cenarios_simulados_sao_detetados_e_registados(self):
        with TemporaryDirectory() as temp:
            resultados = demo_falha.demonstrar(Path(temp) / "demo")
            for resultado in resultados:
                with self.subTest(cenario=resultado["cenario"]):
                    self.assertTrue(resultado["cumprido"], resultado["obtido"])
                    estados = {e["state"] for e in viper.events(Path(resultado["eventos"]).parent)}
                    self.assertIn("simulada", estados)
                    self.assertTrue(estados & {"falhada", "investigar"})


class MonitorRecallTest(unittest.TestCase):
    def avisos(self, recall, referencia):
        with TemporaryDirectory() as temp:
            pasta = Path(temp)
            viper.record(pasta, "teste", "avaliado")
            viper.monitor(pasta, "teste", {"decisoes_em_falta": 0, "latencia_media_ms": None,
                                           "recall_peoes_roi": recall}, reference_recall=referencia)
            return [e for e in viper.events(pasta) if e["state"] == "investigar"]

    def test_alerta_so_quando_a_descida_excede_a_margem(self):
        self.assertEqual(len(self.avisos(0.65, 0.8)), 1)
        self.assertFalse(self.avisos(0.75, 0.8))
        self.assertFalse(self.avisos(0.7, 0.8))  # exatamente na margem
        self.assertFalse(self.avisos(None, 0.8))
        self.assertFalse(self.avisos(0.3, None))


if __name__ == "__main__":
    unittest.main()
