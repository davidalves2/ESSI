# ESSI

## Organização do projeto

| Pasta | Conteúdo |
| --- | --- |
| `dados/kitti-devkit/` | ZIP do KITTI e mapeamento oficial de imagens por trajeto em `mapping/`. |
| `dados/modelos/` | Pesos de partida, como `yolov8n.pt`. |
| `resultados/viper/` | Execuções VIPER por ID, com relatórios, métricas e modelos ajustados. |
| `resultados/kitti/` | CSV por imagem e resumo JSON da prova de viabilidade. |

O KITTI é lido da cache do FiftyOne, `~/fiftyone/kitti/train` por omissão.
O MLflow guarda o histórico comum dos dois projetos em `mlflow.db` e os
artefactos em `mlruns/`, na raiz do projeto.

## VIPER — Pipeline local de perceção visual

O VIPER prepara um subconjunto KITTI 2D, avalia o YOLOv8n pré-treinado,
ajusta dois candidatos e compara-os na validação. Depois de fixar o candidato
selecionado, avalia-o lado a lado com a baseline no teste reservado. Uma
revisão humana pode aprovar o candidato para exportação ONNX verificada.

### Instalação e dados

Na raiz do projeto, com Python 3.14 e o ambiente virtual ativo em PowerShell:

```powershell
python -m pip install -r requirements.txt
python -c "import fiftyone.zoo as z; z.load_zoo_dataset('kitti', split='train')"
New-Item -ItemType Directory -Path dados/modelos -Force
python -c "from ultralytics import YOLO; YOLO('dados/modelos/yolov8n.pt')"
Copy-Item viper.exemplo.json viper.local.json
```

Obtenha o **development kit** do [KITTI Object Detection 2D](https://www.cvlibs.net/datasets/kitti/eval_object.php).
O [ZIP oficial](https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_object.zip) contém os dois ficheiros de mapeamento.
Extraia a pasta que contém `train_mapping.txt` e `train_rand.txt` e indique-a
em `drive_mapping`. Por omissão, o exemplo espera `dados/kitti-devkit/mapping`.
Também pode usar um CSV UTF-8 com cabeçalho `id,drive`, em que `id` é o nome
da imagem sem extensão (por exemplo `000000`) e `drive` é o identificador
comprovado do trajeto, como `2011_09_28_drive_0106_sync` para esse ID.
O manifesto identifica e exclui imagens sem trajeto comprovado. A preparação
requer pelo menos três trajetos distintos.

Configure `dataset_root` para a cache local do FiftyOne (`data/` e `labels/`)
ou para a pasta rotulada do KITTI (`image_2/` e `label_2/`). Os caminhos
relativos resolvem a partir do ficheiro de configuração. Os dados e pesos
ficam locais e o repositório exclui os diretórios de dados, pesos e saídas
geradas. Respeite as condições de utilização do KITTI e da Ultralytics.

O exemplo usa CPU, 200 imagens, uma época por configuração e uma ROI
trapezoidal demonstrativa. Confirme a ROI e o orçamento de treino antes da
avaliação final. Um teste com poucos peões na ROI poderá impedir a aprovação.
A exportação também exige pelo menos 20 imagens de teste.

### Executar e consultar no navegador

```powershell
python viper.py pilot viper.local.json
python viper.py run viper.local.json
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1
```

O piloto corre uma época. Compare o tempo e o pico de RAM em `piloto.json`
com o orçamento antes de fixar o número de épocas e o limite da amostra.
A execução completa gera um manifesto por trajeto (cerca de 70% treino,
15% validação e 15% teste), verifica os hashes, ajusta dois modelos variando
a resolução e guarda a seleção antes de avaliar o teste. O diretório
impresso é `resultados/viper/<id>`. No navegador, abra
[o MLflow local](http://127.0.0.1:5000) e selecione **viper-kitti-2d**.
O parâmetro `mlflow: false` permite uma execução com registo local.

O relatório distingue AP/mAP, que usa previsões até ao mínimo
`ap_confidence` para ordenar por confiança, da decisão e contagens
operacionais, que usam `confidence`. A ROI inclui a fronteira e usa o ponto
médio da base da caixa. O YOLOv8n pré-treinado aproxima `Cyclist` por COCO
`bicycle`. As regiões excluídas são conservadas nas anotações originais para
a avaliação personalizada. O formato de treino YOLO só materializa
as três classes-alvo.

Para explorar as imagens com peões em falta ou paragens falhadas no
FiftyOne, com deteções, anotações e ROI sobrepostas, use o diretório do
run que foi impresso na consola:

```powershell
$run = "resultados/viper/ID_DA_EXECUCAO"
python load_kitti.py --run $run --avaliacao candidato_teste
```

### Rever, exportar e inspecionar falhas

```powershell
python viper.py history $run
python viper.py approve $run --autor "Nome" --motivo "Resultados revistos"
python viper.py export $run
```

Use `reject` com autor e motivo para rejeitar. O controlo de aprovação exige
resultados válidos e compara o recall de peões na ROI e a taxa de paragens
falhadas no mesmo teste. A exportação verifica a paridade em 20 imagens por
classe, confiança, IoU e decisão, e publica `exportacao/` depois da verificação.
O pacote inclui o contrato de inferência e um consumidor ONNX independente.
Para correr o consumidor com os valores guardados no contrato:

```powershell
$contrato = Get-Content "$run/exportacao/contrato.json" -Raw | ConvertFrom-Json
python "$run/exportacao/viper_model.py" "$run/exportacao/modelo.onnx" IMAGEM.png --resolution $contrato.resolution --confidence $contrato.confidence
```

O diário local `events.jsonl` identifica a execução, as etapas, a seleção,
as falhas e as revisões. Se a validação bloquear o treino, corrija a origem
e execute novamente para obter um novo ID. O diário também sinaliza decisões
em falta ou latência média de teste acima de 120% da referência de validação
na mesma configuração. Analise o erro ou a carga da CPU e registe a correção
ou a repetição como nova execução. O diretório `resultados/viper/` e a base MLflow
devem ser conservados em conjunto para auditoria.

```powershell
python -m unittest discover -s tests -v
```

A CI usa amostras sintéticas e um adaptador de teste, incluindo anotações
inválidas, alteração de ficheiros, ausência de aprovação e publicação do
pacote após os controlos. A comparação com modelos e dados reais corre
localmente.

## Reproduzir a prova de viabilidade histórica

Na raiz do projeto, execute em PowerShell com o ambiente Python ativo.

```powershell
python -m pip install mlflow fiftyone ultralytics torch psutil
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
python prova_viabilidade.py --mlflow --imagens 100 --seed 42 --device cpu
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Abra http://127.0.0.1:5000 e selecione o experimento `kitti-yolo`. A primeira execução pode descarregar o KITTI e os pesos do YOLO. Para comparar resoluções nas mesmas imagens, repita a avaliação com a mesma seed e acrescente `--resolucao 320`.

Cada execução regista os parâmetros, a precisão, o recall, as contagens de deteções, os tempos e o uso de memória. O CSV por imagem e o resumo JSON ficam disponíveis nos artefactos do MLflow e em `resultados/kitti/<run_id>/`. Sem `--mlflow`, o script grava os ficheiros diretamente em `resultados/kitti/`.
