"""Avaliação de deteções 2D e da decisão de paragem do VIPER."""

from collections import Counter
from math import isfinite, sqrt
from numbers import Real
from statistics import mean

from viper_data import TARGET_CLASSES


CLASSES = ("car", "pedestrian", "cyclist")
LIMIARES_AP = tuple(percentagem / 100 for percentagem in range(50, 96, 5))
TOLERANCIA = 1e-10


def _coordenada_valida(valor):
    return isinstance(valor, Real) and not isinstance(valor, bool) and 0 <= valor <= 1


def _produto_vetorial(a, b, ponto):
    return (b[0] - a[0]) * (ponto[1] - a[1]) - (b[1] - a[1]) * (ponto[0] - a[0])


def _no_segmento(ponto, a, b):
    return (
        abs(_produto_vetorial(a, b, ponto)) <= TOLERANCIA
        and min(a[0], b[0]) - TOLERANCIA <= ponto[0] <= max(a[0], b[0]) + TOLERANCIA
        and min(a[1], b[1]) - TOLERANCIA <= ponto[1] <= max(a[1], b[1]) + TOLERANCIA
    )


def _segmentos_intersetam(a, b, c, d):
    ab_c, ab_d = _produto_vetorial(a, b, c), _produto_vetorial(a, b, d)
    cd_a, cd_b = _produto_vetorial(c, d, a), _produto_vetorial(c, d, b)
    if ab_c * ab_d < 0 and cd_a * cd_b < 0:
        return True
    return (
        _no_segmento(c, a, b) or _no_segmento(d, a, b)
        or _no_segmento(a, c, d) or _no_segmento(b, c, d)
    )


def _segmentos(roi):
    return zip(roi, roi[1:] + roi[:1])


def validar_roi(roi):
    """Valida e devolve um polígono simples de coordenadas normalizadas."""
    if not isinstance(roi, (list, tuple)) or any(
        not isinstance(ponto, (list, tuple)) or len(ponto) != 2
        or not all(_coordenada_valida(v) for v in ponto)
        for ponto in roi
    ):
        raise ValueError("A ROI exige vértices (x, y) com coordenadas entre 0 e 1.")
    vertices = tuple(tuple(map(float, ponto)) for ponto in roi)
    if len(vertices) > 1 and vertices[0] == vertices[-1]:
        vertices = vertices[:-1]
    if len(vertices) < 3 or len(vertices) != len(set(vertices)):
        raise ValueError("A ROI exige pelo menos três vértices distintos.")
    segmentos = list(_segmentos(vertices))
    area_dupla = sum(a[0] * b[1] - b[0] * a[1] for a, b in segmentos)
    if abs(area_dupla) <= TOLERANCIA:
        raise ValueError("A ROI deve ter área positiva.")
    for i, (a, b) in enumerate(segmentos):
        for j in range(i + 2, len(segmentos)):
            if i == 0 and j == len(segmentos) - 1:
                continue  # O primeiro e o último lado partilham um vértice.
            c, d = segmentos[j]
            if _segmentos_intersetam(a, b, c, d):
                raise ValueError("A ROI não pode intersetar-se.")
    return vertices


def ponto_na_roi(ponto, roi):
    """Testa a inclusão num polígono validado, contando a fronteira."""
    x, y = ponto
    dentro = False
    for a, b in _segmentos(roi):
        if _no_segmento(ponto, a, b):
            return True
        if (a[1] > y) != (b[1] > y):
            x_cruzamento = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x < x_cruzamento:
                dentro = not dentro
    return dentro


def _caixa_na_roi(caixa, roi):
    x1, _, x2, y2 = caixa
    return ponto_na_roi(((x1 + x2) / 2, y2), roi)


def decisao_paragem(deteccoes, roi, confianca=0.25):
    """Devolve True para parar, False para continuar ou None sem previsão."""
    if deteccoes is None:
        return None
    return any(
        deteccao["label"] in CLASSES
        and deteccao.get("confidence", 1.0) >= confianca
        and _caixa_na_roi(deteccao["box"], roi)
        for deteccao in deteccoes
    )


def _area(caixa):
    return (caixa[2] - caixa[0]) * (caixa[3] - caixa[1])


def _intersecao(a, b):
    return (
        max(0, min(a[2], b[2]) - max(a[0], b[0]))
        * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    )


def iou_caixas(a, b):
    """IoU de duas caixas xyxy normalizadas."""
    intersecao = _intersecao(a, b)
    uniao = _area(a) + _area(b) - intersecao
    return intersecao / uniao if uniao > 0 else 0.0


def _validar_detecao(deteccao, identificador, *, previsao=False):
    caixa = deteccao["box"]
    if (
        not isinstance(caixa, (list, tuple)) or len(caixa) != 4
        or not all(_coordenada_valida(v) for v in caixa)
        or not (caixa[0] < caixa[2] and caixa[1] < caixa[3])
    ):
        raise ValueError(f"Caixa inválida na imagem {identificador}: {caixa}")
    if previsao and (
        deteccao["label"] not in CLASSES
        or not _coordenada_valida(deteccao["confidence"])
    ):
        raise ValueError(f"Previsão inválida na imagem {identificador}: {deteccao!r}")


def _correspondencias(previsoes, limiar):
    """Associa previsões ordenadas por confiança a uma caixa livre da classe."""
    associados = set()
    for identificador, _, sobreposicoes, ignorar in previsoes:
        estado = "ignoradas" if ignorar else "fp"
        indice_associado = None
        for indice, iou in sobreposicoes:
            if iou < limiar:
                break
            chave = identificador, indice
            if chave in associados:
                estado = "fp"
                continue
            associados.add(chave)
            estado, indice_associado = "vp", indice
            break
        yield identificador, estado, indice_associado


def _ap(previsoes, limiar, suporte):
    if not suporte:
        return None
    curva = []
    vp = fp = 0
    for _, estado, _ in _correspondencias(previsoes, limiar):
        if estado != "ignoradas":
            vp += estado == "vp"
            fp += estado == "fp"
            curva.append((vp / suporte, vp / (vp + fp)))
    # Envoltória de precisão, amostrada nos 101 níveis de recall do protocolo COCO.
    pontos = [0.0] * 101
    indice = 100
    melhor = 0.0
    for recall, precisao in reversed(curva):
        while indice >= 0 and indice / 100 > recall:
            pontos[indice] = melhor
            indice -= 1
        melhor = max(melhor, precisao)
    return (sum(pontos) + (indice + 1) * melhor) / 101


def _razao(numerador, denominador):
    return numerador / denominador if denominador else None


def intervalo_wilson(acertos, total, z=1.96):
    """Margem de erro de uma proporção (95 % por omissão), adequada a amostras pequenas."""
    if not total:
        return None
    proporcao = acertos / total
    centro = proporcao + z * z / (2 * total)
    margem = z * sqrt(proporcao * (1 - proporcao) / total + z * z / (4 * total * total))
    escala = 1 + z * z / total
    return max(0.0, (centro - margem) / escala), min(1.0, (centro + margem) / escala)


def _registo_imagem(imagem, previsoes, roi, confianca):
    anotacoes = imagem["detections"]
    alvos = [
        {"label": TARGET_CLASSES.get(deteccao["label"], deteccao["label"]), "box": deteccao["box"]}
        for deteccao in anotacoes
    ]
    return {
        "id": imagem["id"],
        "width": imagem["width"],
        "height": imagem["height"],
        "deteccoes": anotacoes,
        "previsoes": previsoes,
        "decisao_referencia": decisao_paragem(alvos, roi),
        "decisao_prevista": decisao_paragem(previsoes, roi, confianca),
        "classes": {label: {"vp": 0, "fp": 0, "fn": 0, "ignoradas": 0} for label in CLASSES},
    }, alvos


def avaliar(imagens, previsoes, roi, confianca=0.25, iou=0.50, altura_minima_peao=25):
    """Avalia uma amostra anotada e devolve métricas e evidência por imagem.

    Cada imagem contém id, width, height e detections de caixas KITTI xyxy
    normalizadas. As previsões, indexadas pelo ID, têm classe canónica, caixa
    normalizada e confiança. Uma previsão ausente ou None significa falha da
    imagem. O AP usa todas as previsões entregues pelo detetor.
    """
    roi = validar_roi(roi)
    if not _coordenada_valida(confianca) or not _coordenada_valida(iou) or iou <= 0:
        raise ValueError("A confiança deve estar em [0, 1] e o IoU em ]0, 1].")
    if not isinstance(altura_minima_peao, Real) or not isfinite(altura_minima_peao) or altura_minima_peao <= 0:
        raise ValueError("A altura mínima de peões deve ser positiva e finita.")
    registos = {}
    referencias = {label: {} for label in CLASSES}
    ranking = {label: [] for label in CLASSES}
    for imagem in imagens:
        identificador = imagem["id"]
        if identificador in registos:
            raise ValueError(f"ID de imagem duplicado: {identificador}")
        detetadas = previsoes.get(identificador)
        for anotacao in imagem["detections"]:
            _validar_detecao(anotacao, identificador)
        for detecao in detetadas or ():
            _validar_detecao(detecao, identificador, previsao=True)
        registo, alvos = _registo_imagem(imagem, detetadas, roi, confianca)
        registos[identificador] = registo
        ignoradas = [alvo["box"] for alvo in alvos if alvo["label"] not in CLASSES]
        for label in CLASSES:
            caixas = [alvo["box"] for alvo in alvos if alvo["label"] == label]
            referencias[label][identificador] = caixas
            registo["classes"][label]["fn"] = len(caixas)
        for detecao in detetadas or ():
            label, caixa = detecao["label"], detecao["box"]
            caixas = referencias[label][identificador]
            sobreposicoes = sorted(
                ((indice, iou_caixas(caixa, alvo)) for indice, alvo in enumerate(caixas)),
                key=lambda par: par[1],
                reverse=True,
            )
            ignorar = any(_intersecao(caixa, zona) > 0.5 * _area(caixa) for zona in ignoradas)
            ranking[label].append((identificador, detecao["confidence"], sobreposicoes, ignorar))
    if not registos:
        raise ValueError("A avaliação requer pelo menos uma imagem.")

    classes = {}
    acertos_peoes = set()
    for label in CLASSES:
        ordenadas = sorted(ranking[label], key=lambda p: p[1], reverse=True)
        operacionais = (previsao for previsao in ordenadas if previsao[1] >= confianca)
        for identificador, estado, indice in _correspondencias(operacionais, iou):
            contagens = registos[identificador]["classes"][label]
            contagens[estado] += 1
            if estado == "vp":
                contagens["fn"] -= 1
                if label == "pedestrian":
                    acertos_peoes.add((identificador, indice))
        totais = {
            campo: sum(registo["classes"][label][campo] for registo in registos.values())
            for campo in ("vp", "fp", "fn", "ignoradas")
        }
        suporte = totais["vp"] + totais["fn"]
        aps = [_ap(ordenadas, limiar, suporte) for limiar in LIMIARES_AP]
        classes[label] = {
            **totais,
            "suporte": suporte,
            "precisao": _razao(totais["vp"], totais["vp"] + totais["fp"]),
            "recall": _razao(totais["vp"], suporte),
            "AP_50": aps[0],
            "AP_50_95": mean(aps) if suporte else None,
        }

    peoes_roi = set()
    peoes_altura = set()
    for identificador, caixas in referencias["pedestrian"].items():
        altura = registos[identificador]["height"]
        for indice, caixa in enumerate(caixas):
            chave = identificador, indice
            if _caixa_na_roi(caixa, roi):
                peoes_roi.add(chave)
            if (caixa[3] - caixa[1]) * altura >= altura_minima_peao - TOLERANCIA:
                peoes_altura.add(chave)

    paragens = Counter(
        (r["decisao_referencia"], r["decisao_prevista"]) for r in registos.values()
    )
    vp, fp = paragens[True, True], paragens[False, True]
    fn, vn = paragens[True, False], paragens[False, False]
    aps50 = [m["AP_50"] for m in classes.values() if m["suporte"]]
    aps50_95 = [m["AP_50_95"] for m in classes.values() if m["suporte"]]
    return {
        "classes": classes,
        "mAP_50": mean(aps50) if aps50 else None,
        "mAP_50_95": mean(aps50_95) if aps50_95 else None,
        "recall_peoes_25px": _razao(len(acertos_peoes & peoes_altura), len(peoes_altura)),
        "suporte_peoes_25px": len(peoes_altura),
        "recall_peoes_roi": _razao(len(acertos_peoes & peoes_roi), len(peoes_roi)),
        "suporte_peoes_roi": len(peoes_roi),
        "taxa_paragens_falhadas": _razao(fn, vp + fn),
        "taxa_paragens_desnecessarias": _razao(fp, vn + fp),
        "suporte_paragens": vp + fn + paragens[True, None],
        "suporte_sem_paragem": vn + fp + paragens[False, None],
        "paragens": {"vp": vp, "fp": fp, "fn": fn, "vn": vn},
        "decisoes_em_falta": paragens[True, None] + paragens[False, None],
        "imagens": len(registos),
        "protocolo": {
            "roi": roi,
            "confianca": confianca,
            "iou": iou,
            "altura_minima_peao_px": altura_minima_peao,
            "limiares_AP": LIMIARES_AP,
        },
        "por_imagem": list(registos.values()),
    }
