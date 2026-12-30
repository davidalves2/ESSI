from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cenario import PEAO, DetetorFalso, criar_config, detetor_falso, ler_config
import viper
from viper_metrics import intervalo_wilson


TUDO = [[0, 0], [1, 0], [1, 1], [0, 1]]
CANTO = [[0, 0], [0.1, 0], [0.1, 0.1], [0, 0.1]]  # Nenhum peão tem a base aqui.


class ZonasTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.raiz = Path(temp.name).resolve()  # No Windows, o TEMP pode vir com nomes abreviados.

    def test_usa_so_a_validacao_e_uma_previsao_por_imagem(self):
        config = ler_config(self.raiz)
        vistas = []

        def detetor(adapter, pesos, **opcoes):
            self.assertTrue(opcoes["baseline"])
            modelo = DetetorFalso(pesos, **opcoes)

            def predict(imagem, *, confidence):
                vistas.append(Path(imagem).stem)
                ve_o_peao = int(vistas[-1]) % 2 == 0
                return [{"label": "pedestrian", "box": PEAO, "confidence": 0.9}] if ve_o_peao else []

            modelo.predict = predict
            return modelo

        with patch("viper.load_detector", side_effect=detetor):
            zonas = viper.read_json(viper.compare_zones(config, {"tudo": TUDO, "canto": CANTO}))["zonas"]
        manifesto = viper.prepare_dataset(self.raiz, self.raiz / "drive.csv", self.raiz / "dados", config["seed"])
        validacao = [amostra["id"] for amostra in manifesto["samples"] if amostra["split"] == "val"]
        self.assertEqual(sorted(vistas), sorted(validacao))
        self.assertEqual(zonas["tudo"]["peoes_na_zona"], len(validacao))
        self.assertEqual(zonas["tudo"]["peoes_vistos"], sum(int(nome) % 2 == 0 for nome in validacao))
        self.assertEqual(zonas["canto"]["peoes_na_zona"], 0)
        self.assertIsNone(zonas["canto"]["recall_peoes_roi"])
        self.assertIsNone(zonas["canto"]["pedestrian_recall_threshold"])

    @patch("viper.load_detector", side_effect=detetor_falso)
    def test_limiar_coincide_com_a_baseline_da_execucao_completa(self, _):
        config = ler_config(self.raiz)
        comparacao = viper.read_json(viper.compare_zones(config, {"tudo": TUDO, "canto": CANTO}))
        execucao = viper.start(config)
        relatorio = viper.audited_report(execucao, viper.events(execucao))
        self.assertEqual(comparacao["manifest_sha256"], relatorio["manifest_sha256"])
        zona, esperado = comparacao["zonas"]["tudo"], relatorio["evaluation"]["baseline_val"]["metrics"]
        self.assertEqual(zona["recall_peoes_roi"], esperado["recall_peoes_roi"])
        self.assertLessEqual(zona["pedestrian_recall_threshold"], esperado["recall_peoes_roi"])
        self.assertAlmostEqual(zona["pedestrian_recall_threshold"], esperado["recall_peoes_roi"], delta=1e-4)

    @patch("viper.load_detector", side_effect=detetor_falso)
    def test_comando_mostra_a_tabela_e_guarda_o_resultado(self, _):
        ficheiro, zonas = criar_config(self.raiz), self.raiz / "zonas.json"
        viper.write_json(zonas, {"tudo": TUDO, "canto": CANTO})
        saida = io.StringIO()
        with patch("sys.argv", ["viper.py", "zones", str(ficheiro), str(zonas)]), redirect_stdout(saida):
            viper.main()
        self.assertIn("tudo", saida.getvalue())
        self.assertIn("sem dados", saida.getvalue())
        guardado, = (self.raiz / "resultados" / "zonas").glob("*.json")
        self.assertIn(str(guardado), saida.getvalue())

    def test_rejeita_zonas_invalidas(self):
        ficheiro = self.raiz / "zonas.json"
        for conteudo, erro in (({"uma": TUDO}, "duas zonas"), ([TUDO, CANTO], "duas zonas"),
                               ({"boa": TUDO, "torta": [[0, 0], [1, 1]]}, "Zona torta")):
            with self.subTest(erro=erro):
                viper.write_json(ficheiro, conteudo)
                with self.assertRaisesRegex(ValueError, erro):
                    viper.load_zones(ficheiro)

    def test_exemplo_inclui_a_zona_atual_da_configuracao(self):
        raiz = Path(viper.__file__).resolve().parent
        zonas = viper.load_zones(raiz / "zonas.exemplo.json")
        self.assertEqual(len(zonas), 3)
        self.assertEqual(zonas["atual"], viper.read_json(raiz / "viper.exemplo.json")["roi"])

    def test_margem_de_erro_diminui_com_mais_peoes(self):
        for acertos, total, esperado in ((8, 10, (0.490, 0.943)), (80, 100, (0.711, 0.867))):
            for obtido, valor in zip(intervalo_wilson(acertos, total), esperado):
                self.assertAlmostEqual(obtido, valor, places=3)
        self.assertIsNone(intervalo_wilson(0, 0))


if __name__ == "__main__":
    unittest.main()
