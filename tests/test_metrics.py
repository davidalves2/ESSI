import unittest

from viper_metrics import avaliar, decisao_paragem, ponto_na_roi, validar_roi


ROI = [(0.2, 0.6), (0.8, 0.6), (0.8, 1.0), (0.2, 1.0)]


def imagem(identificador, *anotacoes):
    return {"id": identificador, "width": 100, "height": 100, "detections": list(anotacoes)}


def anotacao(classe, caixa):
    return {"label": classe, "box": caixa}


def previsao(classe, caixa, confianca):
    return {"label": classe, "box": caixa, "confidence": confianca}


class MetricasTest(unittest.TestCase):
    def test_roi_inclui_a_fronteira_e_rejeita_poligonos_invalidos(self):
        poligono = validar_roi(ROI)
        self.assertTrue(ponto_na_roi((0.2, 0.6), poligono))
        self.assertTrue(ponto_na_roi((0.5, 0.8), poligono))
        self.assertFalse(ponto_na_roi((0.5, 0.59), poligono))
        caixa = (0.4, 0.35, 0.6, 0.6)
        self.assertTrue(decisao_paragem([previsao("pedestrian", caixa, 0.25)], poligono))
        self.assertFalse(decisao_paragem([previsao("pedestrian", caixa, 0.249)], poligono))
        for invalido in (
            None,
            [(0, 0), (1, 0), (0.5, 0)],
            [(0, 0), (1, 1), (0.3, 1), (1, 0)],
            [(0, 0), (1.1, 0), (0, 1)],
        ):
            with self.subTest(roi=invalido), self.assertRaises(ValueError):
                validar_roi(invalido)

    def test_duplicada_conta_como_fp_e_regiao_excluida_ignora_caixa_sem_alvo(self):
        caixa = (0.4, 0.35, 0.6, 0.6)
        caixa_ignorada = (0.4, 0.65, 0.6, 0.8)
        ignorar = anotacao("DontCare", (0.3, 0.25, 0.7, 0.9))
        resultado = avaliar(
            [
                imagem("a", anotacao("Person_sitting", caixa), ignorar),
                imagem("b", anotacao("Pedestrian", caixa_ignorada)),
                imagem("c", ignorar),
            ],
            {
                "a": [previsao("pedestrian", caixa, 0.9), previsao("pedestrian", caixa, 0.8)],
                "b": [],
                "c": [previsao("pedestrian", caixa_ignorada, 0.7)],
            },
            ROI,
        )
        peoes = resultado["classes"]["pedestrian"]
        self.assertEqual([peoes[k] for k in ("vp", "fp", "fn", "ignoradas")], [1, 1, 1, 1])
        self.assertAlmostEqual(peoes["AP_50"], 51 / 101)
        self.assertEqual(resultado["recall_peoes_25px"], 1)
        self.assertEqual(resultado["suporte_peoes_25px"], 1)
        self.assertEqual(resultado["recall_peoes_roi"], 0.5)
        self.assertEqual(resultado["suporte_peoes_roi"], 2)
        self.assertEqual(resultado["paragens"], {"vp": 1, "fp": 1, "fn": 1, "vn": 0})

    def test_ap_inclui_deteccoes_abaixo_da_confianca_operacional(self):
        caixa = (0.1, 0.1, 0.4, 0.3)
        deslocada = (0.15, 0.1, 0.45, 0.3)  # IoU 5/7, cobre .50 a .70.
        resultado = avaliar(
            [imagem("a", anotacao("Cyclist", caixa))],
            {"a": [previsao("cyclist", deslocada, 0.1)]},
            ROI,
        )
        self.assertEqual(resultado["mAP_50"], 1)
        self.assertEqual(resultado["mAP_50_95"], 0.5)
        self.assertEqual(resultado["classes"]["cyclist"]["recall"], 0)
        self.assertIsNone(resultado["classes"]["car"]["AP_50"])
        self.assertIsNone(resultado["recall_peoes_roi"])

    def test_decisao_em_falta_fica_fora_da_matriz_de_paragem(self):
        carro = anotacao("Van", (0.4, 0.55, 0.6, 0.8))
        resultado = avaliar(
            [imagem("falha", carro), imagem("sem_deteccoes", carro), imagem("livre")],
            {"falha": None, "sem_deteccoes": [], "livre": []},
            ROI,
        )
        self.assertEqual(resultado["classes"]["car"]["fn"], 2)
        self.assertEqual(resultado["suporte_paragens"], 2)
        self.assertEqual(resultado["decisoes_em_falta"], 1)
        self.assertEqual(resultado["paragens"], {"vp": 0, "fp": 0, "fn": 1, "vn": 1})
        self.assertEqual(resultado["taxa_paragens_falhadas"], 1)
        self.assertIsNone(resultado["por_imagem"][0]["decisao_prevista"])

    def test_avaliacao_rejeita_caixa_e_confianca_invalidas(self):
        for detecao in (
            previsao("pedestrian", (0.5, 0.4, 0.4, 0.6), 0.9),
            previsao("pedestrian", (0.4, 0.4, 0.5, 0.6), float("nan")),
            previsao("unknown", (0.4, 0.4, 0.5, 0.6), 0.9),
        ):
            with self.subTest(detecao=detecao), self.assertRaises(ValueError):
                avaliar([imagem("a")], {"a": [detecao]}, ROI)
