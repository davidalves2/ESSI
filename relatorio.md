# Secções do relatório

## 6.3 Error Analysis

### Âmbito e evidência disponível

A análise de erros deve usar a avaliação do conjunto de teste reservado de uma
execução VIPER. O repositório não inclui uma execução real nem os pesos locais
do modelo; por isso, esta secção não atribui frequências, métricas ou exemplos
visuais a resultados que não estão disponíveis. Os testes automáticos usam
dados sintéticos e detetores falsos e validam a lógica da pipeline, não o
desempenho do modelo real.

Cada avaliação VIPER regista métricas por classe e evidência por imagem em
`<run>/<avaliacao>.por_imagem.json`. Os campos `vp`, `fp`, `fn` e `ignoradas`
permitem separar deteções corretas, falsas, objetos não detetados e regiões
ignoradas. `decisao_referencia`, `decisao_prevista` e `previsoes` permitem
analisar os erros da regra de paragem sem os confundir com erros de caixa.
O `events.jsonl` acrescenta falhas de execução e alertas de monitorização.

### Categorias a analisar

| Categoria | Como identificar na evidência | Interpretação |
| --- | --- | --- |
| Falso negativo de deteção | `fn` positivo na classe ou imagem | Objeto anotado sem caixa correspondente. Verificar tamanho, oclusão, confiança e condições da imagem antes de atribuir uma causa. |
| Falso positivo ou duplicado | `fp` positivo | Previsão sem correspondência livre da classe; pode também ser uma segunda caixa para o mesmo objeto. |
| Erro de classe | `fp` numa classe e anotação correspondente noutra | Rever a associação entre classes do KITTI e a taxonomia do modelo. |
| Erro de decisão | Referência e previsão de paragem diferentes | Comparar a caixa e o seu ponto médio inferior com a ROI; uma caixa correta pode ainda produzir uma decisão incorreta. |
| Decisão em falta | `decisao_prevista` igual a `null` | A inferência não produziu uma decisão utilizável, por exemplo devido a imagem ilegível; não deve ser contabilizada como `NO-STOP`. |
| Deteção ignorada | `ignoradas` positivo | A previsão sobrepõe-se a uma região anotada como excluída e não entra na contagem operacional de falsos positivos. |

A decisão de referência e a decisão prevista usam o ponto médio da base da
caixa e incluem a fronteira da ROI. Assim, imagens próximas da fronteira
devem ser inspecionadas separadamente. A classe KITTI `Cyclist` é aproximada
pela classe COCO `bicycle`; essa diferença semântica pode contribuir para
erros de classe ou de deteção, mas a sua contribuição não foi medida.

### Procedimento de análise

Para cada run real, comparar `baseline_teste` com `candidato_teste` e
inspecionar as mesmas imagens em `candidato_teste.por_imagem.json`. Agrupar
os casos por classe, suporte, altura do peão, posição do ponto de base na ROI
e estado da decisão. Usar `load_kitti.py --run <run> --avaliacao
candidato_teste` para uma inspeção visual das caixas, anotações e ROI. Cruzar
os casos com o `events.jsonl`; os eventos `investigar` assinalam decisões em
falta, latência média superior a 120% da referência de validação e uma descida
do recall de peões na ROI superior a 0,10 face à validação.

O `demo_falha.py` testa, em modo sintético, deteção de adulteração de ficheiros
e degradação deliberada de imagens. Esses cenários demonstram mecanismos de
controlo e não são resultados experimentais do baseline nem estimativas de
robustez.

## 6.4 Model Card

### Identificação

- **Nome:** baseline de deteção 2D do VIPER.
- **Família/tamanho:** YOLOv8n carregado a partir dos pesos locais definidos
  em `weights` na configuração.
- **Tipo:** detetor de objetos em imagens estáticas. Não é um sistema de
  condução autónoma nem um controlador de travagem.
- **Proveniência:** a execução regista o SHA-256 dos pesos e as versões do
  software em `proveniencia.json` e `relatorio.json`. Os pesos não estão
  incluídos no repositório.

### Utilização prevista

Uso académico local para explorar deteção de veículos e peões, visualizar
uma ROI e demonstrar a regra de decisão de paragem. A saída é uma indicação
experimental para revisão humana; não deve ser usada para controlar um
veículo, proteger pessoas ou substituir um sistema certificado.

### Dados e classes

O projeto avalia o baseline sobre o subconjunto KITTI Object Detection 2D
preparado localmente. A preparação agrupa imagens por trajeto antes de
separar treino, validação e teste, para evitar que um trajeto atravesse os
conjuntos. O baseline COCO mapeia `car` para `car`, `person` para `pedestrian`
e `bicycle` para `cyclist`. A bicicleta é apenas uma aproximação à anotação
KITTI `Cyclist`, que inclui a pessoa. A configuração de exemplo usa seed 42;
os caminhos, tamanho da amostra e ROI da instalação local podem diferir.

### Entradas, saídas e decisão

A entrada é uma imagem RGB. O adaptador existente aplica letterbox centrada
e normaliza as caixas para `xyxy` no intervalo [0, 1]. A resolução baseline
é a primeira resolução da configuração (640 px no exemplo) e a confiança
operacional padrão do exemplo é 0,25. A aplicação Streamlit permite alterar
a confiança para a inferência apresentada, mantendo a ROI da configuração.
Uma previsão `STOP` é emitida quando pelo menos uma deteção com confiança
suficiente tem o ponto médio da base dentro da ROI; caso contrário, o
resultado é `NO-STOP`.

### Desempenho e limitações

Não há resultados reais de avaliação anexados ao repositório, pelo que não
são declarados valores de precisão, recall, mAP, latência ou taxa de erro.
Use as métricas e os dados por imagem de um run local para completar essa
avaliação. O conjunto KITTI utilizado tem cobertura limitada de locais,
condições meteorológicas e cenários; objetos pequenos, oclusões, mudança de
domínio, diferenças entre COCO e KITTI e a escolha manual da ROI são riscos
relevantes. Uma regra aplicada a uma imagem estática não modela movimento,
distância de travagem, incerteza temporal ou comportamento físico.

### Supervisão e monitorização

Requer revisão humana e comparação com a baseline antes de qualquer decisão
sobre um candidato. Os runs conservam relatório, métricas por imagem e
`events.jsonl`; os alertas de monitorização existentes ajudam a identificar
resultados incompletos ou regressões face à validação. Um alerta não prova
uma causa e deve levar à inspeção dos dados, previsões e carga de execução.

## 7.5 Streamlit application

A aplicação `app_streamlit.py` fornece uma interface web executada localmente
com `streamlit run app_streamlit.py --server.address 127.0.0.1`. Lê uma
configuração VIPER existente e reutiliza `load_detector` com `baseline=True`,
os pesos locais, a resolução e a ROI já configurados; não treina nem cria
uma variante do modelo.

No separador **Inferência baseline**, o utilizador carrega uma imagem e vê a
imagem anotada com as caixas de deteção e o polígono da zona de paragem. A
confiança operacional é ajustável e a decisão é apresentada como `STOP` ou
`NO-STOP`; `NO DECISION` distingue uma previsão ausente. O upload é escrito
numa pasta temporária local que é removida depois da inferência. Cada clique
em **Executar inferência** cria um diretório único dentro de `output`, regista
os eventos de início e conclusão através do diário VIPER e guarda
`resultado.json` com o nome e as dimensões da imagem, deteções, limiar,
decisão e latência medida. As falhas ficam registadas como eventos falhados e
alertas de monitorização; uma decisão em falta também gera um alerta. Não se
aplicam limiares de latência sem uma referência válida.

No separador **Execuções e eventos**, a interface lê os diretórios locais de
VIPER, lista runs completos ou falhados, apresenta as métricas registadas no
relatório e permite inspecionar os resultados de inferência, os alertas
`investigar` e o diário completo, incluindo runs de treino/avaliação
anteriores. A consulta é somente de leitura e não modifica os artefactos do
run. Não exige o serviço MLflow para apresentar os registos locais.

Os testes de `tests/test_app_streamlit.py` cobrem ficheiros temporários,
desenho da ROI e das caixas, decisões, persistência de inferências e respetivos
eventos, falhas, descoberta de vários runs e compatibilidade com o histórico
VIPER, sem carregar pesos nem exigir uma instalação ativa do Streamlit.
