# ESSI

## Organização do projeto

| Pasta | Conteúdo |
| --- | --- |
| `dados/kitti-devkit/` | ZIP do KITTI e mapeamento oficial de imagens por trajeto em `mapping/`. |
| `dados/modelos/` | Pesos de partida, como `yolov8n.pt`. |
| `resultados/viper/` | Execuções VIPER por ID, com relatórios, métricas e modelos ajustados. |
| `resultados/zonas/` | Comparações de zonas de paragem na validação. |
| `resultados/demo-falha/` | Registos da demonstração controlada de falhas. |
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

Requisitos: Git, Python 3.14 e espaço em disco para o KITTI (cerca de 12,6 GB)
e para o ambiente Python (6,6 GB medidos em Linux com o `torch` por omissão).
Não é precisa GPU.

**1. Obter o código e criar o ambiente virtual**

Windows (PowerShell):

```powershell
git clone https://github.com/davidalves2/ESSI.git
cd ESSI
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux/Mac (bash ou zsh):

```bash
git clone https://github.com/davidalves2/ESSI.git
cd ESSI
python3.14 -m venv .venv
source .venv/bin/activate
```

Com o ambiente ativo, `python` é o Python 3.14 nos três sistemas. Se abrir um
terminal novo, volte a ativá-lo.

**2. Instalar as dependências**

Só em Linux e sem GPU, pode instalar antes a versão CPU do PyTorch, para não
descarregar as bibliotecas da NVIDIA:

```bash
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
```

Em todos os sistemas:

```shell
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python demo_falha.py
```

As duas últimas linhas confirmam a instalação sem precisar do KITTI nem dos pesos.

**3. Obter os dados, os pesos e a configuração**

Windows (PowerShell):

```powershell
python -c "import fiftyone.zoo as z; z.load_zoo_dataset('kitti', split='train')"
New-Item -ItemType Directory -Path dados/modelos -Force
python -c "from ultralytics import YOLO; YOLO('dados/modelos/yolov8n.pt')"
Copy-Item viper.exemplo.json viper.local.json
```

Linux/Mac:

```bash
python -c "import fiftyone.zoo as z; z.load_zoo_dataset('kitti', split='train')"
mkdir -p dados/modelos
python -c "from ultralytics import YOLO; YOLO('dados/modelos/yolov8n.pt')"
cp viper.exemplo.json viper.local.json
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

### Escolher a zona de paragem e o limiar de aprovação

```shell
python viper.py zones viper.local.json zonas.exemplo.json
```

O comando compara as zonas de `zonas.exemplo.json` com a baseline, só nas
imagens de validação e sem treinar. Copie para `viper.local.json` a `roi` e o
`pedestrian_recall_threshold` da zona escolhida e mantenha `seed`, `limit`,
`resolutions` e `confidence`. Com o limiar a `null`, a execução é avaliada, mas
nenhum modelo pode ser aprovado.

### Executar e consultar no navegador

Os comandos são iguais em Windows, Linux e Mac:

```shell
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
# Windows (PowerShell)
$run = "resultados/viper/ID_DA_EXECUCAO"
python load_kitti.py --run $run --avaliacao candidato_teste
```

```bash
# Linux/Mac
run="resultados/viper/ID_DA_EXECUCAO"
python load_kitti.py --run "$run" --avaliacao candidato_teste
```

### Rever, exportar e inspecionar falhas

Com a variável `run` definida acima (em Windows, Linux e Mac):

```shell
python viper.py history "$run"
python viper.py approve "$run" --autor "Nome" --motivo "Resultados revistos"
python viper.py export "$run"
```

Use `reject` com autor e motivo para rejeitar. O controlo de aprovação exige
resultados válidos, um recall de peões na ROI não inferior a
`pedestrian_recall_threshold` e resultados não piores do que os da baseline no
recall de peões na ROI e na taxa de paragens falhadas, no mesmo teste. A exportação verifica a paridade em 20 imagens por
classe, confiança, IoU e decisão, e publica `exportacao/` depois da verificação.
O pacote inclui o contrato de inferência e um consumidor ONNX independente.
Para correr o consumidor com os valores guardados no contrato:

```powershell
# Windows (PowerShell)
$contrato = Get-Content "$run/exportacao/contrato.json" -Raw | ConvertFrom-Json
python "$run/exportacao/viper_model.py" "$run/exportacao/modelo.onnx" IMAGEM.png --resolution $contrato.resolution --confidence $contrato.confidence
```

```bash
# Linux/Mac
campo() { python -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8'))[sys.argv[2]])" "$run/exportacao/contrato.json" "$1"; }
python "$run/exportacao/viper_model.py" "$run/exportacao/modelo.onnx" IMAGEM.png --resolution "$(campo resolution)" --confidence "$(campo confidence)"
```

O diário local `events.jsonl` identifica a execução, as etapas, a seleção,
as falhas e as revisões. Se a validação bloquear o treino, corrija a origem
e execute novamente para obter um novo ID. O diário também sinaliza decisões
em falta, latência média de teste acima de 120% da referência de validação
na mesma configuração ou uma descida do recall de peões na ROI superior a 0,10
face à validação (`MAX_RECALL_DROP`, em `viper.py`). Analise o erro ou a carga da CPU e registe a correção
ou a repetição como nova execução. O diretório `resultados/viper/` e a base MLflow
devem ser conservados em conjunto para auditoria.

### Aplicação Streamlit local

O separador **Inferência baseline** permite carregar uma imagem local e visualizar as deteções, a zona de paragem e a decisão STOP/NO-STOP.

O ficheiro carregado é temporário e removido após a inferência. A aplicação não treina nem envia imagens para serviços externos. Cada inferência cria um run local com events.jsonl e esultado.json.

O separador **Execuções e eventos** resume os runs existentes, incluindo o nome da imagem, decisão, latência, métricas e eventos investigar.

Descrição das secções do relatório: [elatorio.md](relatorio.md).
### Demonstração controlada de falhas

```shell
python demo_falha.py
python demo_falha.py --run "$run"
```

O script simula duas falhas numa cópia dos dados: uma anotação alterada depois
do registo e imagens de teste escuras e desfocadas. Sem
`--run`, usa dados e um detetor sintéticos. Com `--run`, usa os dados e o modelo
de uma execução avaliada, sem a alterar. Mostra o comportamento esperado e o
obtido, guarda os registos em `resultados/demo-falha/` e termina com código 0
se os dois cenários forem detetados.

### Testes automáticos

```shell
python -m unittest discover -s tests -v
```

A CI usa amostras sintéticas e um adaptador de teste, incluindo anotações
inválidas, alteração de ficheiros, ausência de aprovação e publicação do
pacote após os controlos. A comparação com modelos e dados reais corre
localmente.

## Reproduzir a prova de viabilidade histórica

Na raiz do projeto, com o ambiente Python ativo e as dependências instaladas:

```powershell
# Windows (PowerShell)
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
python prova_viabilidade.py --mlflow --imagens 100 --seed 42 --device cpu
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

```bash
# Linux/Mac
export MLFLOW_TRACKING_URI="sqlite:///mlflow.db"
python prova_viabilidade.py --mlflow --imagens 100 --seed 42 --device cpu
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Abra http://127.0.0.1:5000 e selecione o experimento `kitti-yolo`. A primeira execução pode descarregar o KITTI e os pesos do YOLO. Para comparar resoluções nas mesmas imagens, repita a avaliação com a mesma seed e acrescente `--resolucao 320`.

Cada execução regista os parâmetros, a precisão, o recall, as contagens de deteções, os tempos e o uso de memória. O CSV por imagem e o resumo JSON ficam disponíveis nos artefactos do MLflow e em `resultados/kitti/<run_id>/`. Sem `--mlflow`, o script grava os ficheiros diretamente em `resultados/kitti/`.
