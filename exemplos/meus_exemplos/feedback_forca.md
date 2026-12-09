# Feedback de força para calcular o comando descendente

Script: `exemplos/meus_exemplos/simular_feedback_forca.py`

## Objetivo

Até aqui (`simular_artigo.py`) o comando descendente era um perfil fixo (trapézio
em pps), definido antes da simulação. Com o feedback, o comando passa a ser
calculado **durante** a simulação a partir do erro entre a força desejada e a
força produzida pelo músculo, como um controlador cortical em malha fechada:

```
e(t)     = F_alvo(t) − F(t − atraso)
drive(t) = feedforward(t) + Kp·e(t) + Ki·∫e dt   (+ ruído)
drive(t) limitado a [0, drive_maximo_pps]
```

A ideia é fixar a **mesma força-alvo** nas condições Normal e DPN e observar o
comando descendente que cada uma precisa e a estabilidade da força (CV).

## Como rodar

```bash
# malha fechada (usa o bloco feedback_forca do YAML, ver abaixo)
uv run python exemplos/meus_exemplos/simular_feedback_forca.py settings/parametros_normal.yaml 1

# malha aberta, com a força calculada online (útil para calibrar)
uv run python exemplos/meus_exemplos/simular_feedback_forca.py settings/parametros_normal.yaml 1 --malha-aberta

# opções: [seed | --todas] [--sem-janela] [--malha-aberta]
```

## Diagrama de blocos

```mermaid
flowchart LR
    REF["Força-alvo<br/>F_alvo(t)<br/><small>referencia</small>"]
    OUT(["Força<br/>F(t)"])

    subgraph CTRL["Córtex: controlador (Python, a cada 0,1 ms)"]
        direction LR
        SOMA(("Σ"))
        PI["Controlador PI<br/>Kp·e + Ki·∫e dt<br/><small>anti-windup</small>"]
        FF["Feedforward<br/><small>usar_feedforward</small>"]
        RUI["Ruído<br/><small>ruido_std</small>"]
        SOMA2(("Σ"))
        SAT["Saturação<br/>0 ≤ u ≤ <small>drive_maximo_pps</small>"]
    end

    subgraph REDE["Rede neural (NEURON)"]
        DD["Neurônios<br/>corticoespinhais<br/><small>Poisson</small>"]
        MN["Motoneurônios<br/>α"]
    end

    subgraph MUSC["Músculo (ForcaOnline)"]
        FOR["Soma de twitches<br/>de Fuglevand<br/>× ganho não linear"]
    end

    ATR["Atraso do<br/>feedback<br/><small>atraso_feedback_ms</small>"]

    REF -- "(+)" --> SOMA
    SOMA -- "e(t)" --> PI --> SOMA2
    REF -.-> FF -.-> SOMA2
    RUI --> SOMA2
    SOMA2 --> SAT
    SAT -- "u(t)<br/>pps" --> DD
    DD -- "disparos" --> MN
    MN -- "disparos<br/>+ 1 ms + axonal" --> FOR
    FOR --> OUT
    FOR --> ATR
    ATR -- "(−) F(t − atraso)" --> SOMA
```

Também em arquivo, na pasta `diagramas/`: fonte Mermaid
([`malha_fechada_feedback_forca.mmd`](diagramas/malha_fechada_feedback_forca.mmd)),
vetorial ([`.svg`](diagramas/malha_fechada_feedback_forca.svg)) e imagem
([`.png`](diagramas/malha_fechada_feedback_forca.png)). Se mudar o diagrama
aqui, atualize o `.mmd` e gere de novo o SVG e o PNG (ex.: no
[Mermaid Live Editor](https://mermaid.live)).

| Bloco | No código | Parâmetros no YAML |
|---|---|---|
| Força-alvo | `gerar_referencia()` | `feedback_forca.referencia` |
| Σ e controlador PI | `ControladorPI.atualizar()` | `feedback_forca.kp_pps_por_N`, `ki_pps_por_N_s` |
| Feedforward (tracejado, opcional) | `drive_ff` | `feedback_forca.usar_feedforward`, `comando_descendente.nivel_platô_pps` |
| Ruído | `ruido` | `comando_descendente.ruido_std` |
| Saturação | `ControladorPI` e o laço principal | `feedback_forca.drive_maximo_pps` |
| Neurônios corticoespinhais | `DescendingDrive__Pool`, `dd_cell.integrate(u)` | `numero_neuronios_corticoespinhais` |
| Motoneurônios α | `AlphaMN__Pool` (DD → aMN com p = 0,5 e 0,15 µS) | `numero_motoneuronios`, `forca_minima_N`/`forca_maxima_N` (limiares), `velocidade_conducao_*` |
| Músculo | `ForcaOnline` | `tempo_contracao_maximo_ms`, `fator_espalhamento_tempo`, `forca_minima_N` |
| Atraso do feedback | `forca.forca(k - atraso_passos)` | `feedback_forca.atraso_feedback_ms` |

- O diagrama junta as duas saturações do código num bloco só: o PI satura a
  própria saída (é ali que atua o anti-windup), depois o ruído é somado e o
  comando é limitado de novo a `[0, drive_maximo_pps]`.
- Em malha aberta (`--malha-aberta` ou `ativo: false`), o PI e o caminho de
  feedback saem: `u(t) = feedforward(t) + ruído`.
- Além do atraso do feedback, a malha tem os atrasos sinápticos, o atraso
  neuromuscular (1 ms + condução axonal) e a subida dos twitches (dezenas de
  ms). Juntos, eles limitam os ganhos do PI.

## Como funciona

A simulação usa as mesmas populações e conexões do `simular_artigo.py`
(DD → aMN com p = 0,5 e 0,15 µS; limiares de recrutamento iguais). O que muda
é o laço principal, escrito em Python, que a cada passo de 0,1 ms faz:

1. lê a força "sentida" pelo córtex: `F(t − atraso_feedback_ms)`;
2. calcula o erro em relação à força-alvo em N (`feedback_forca.referencia`);
3. calcula o comando com o PI, soma o ruído e limita a `[0, drive_maximo_pps]`;
4. entrega o comando aos neurônios corticoespinhais (`dd_cell.integrate(u)`);
5. avança o NEURON (`h.fadvance()`);
6. lê os disparos novos dos motoneurônios e soma os twitches correspondentes no
   buffer de força (`forca.adicionar_disparo(...)`).

Não há callback: o NEURON não chama nenhuma função Python. O feedback inteiro
acontece nesse laço.

### Gravação dos disparos (sem callback Python)

Cada motoneurônio ganha uma `NetCon` sem alvo, que só grava os disparos em dois
vetores do NEURON:

```python
nc = h.NetCon(cell.soma(0.5)._ref_v, None, sec=cell.soma)
nc.threshold = 50
nc.record(tvec_mn, idvec_mn, i)   # tempo e índice de cada disparo
```

Depois de cada `h.fadvance()`, o laço lê as entradas novas de
`tvec_mn`/`idvec_mn` e chama `forca.adicionar_disparo(i, t, atraso_i)`, com
`atraso_i = 1 ms + cell.axon_delay__ms` (mesma regra do MyoGen).

A primeira versão recebia os disparos por `network.connect_to_muscle(...)`, que
registra uma função Python nas NetCons. Ao destruir essas NetCons (no fim do
processo ou no `gc.collect()` entre seeds com `--todas`), o NEURON dava
*segmentation fault* (`PreSyn::~PreSyn` → `HocCommand::~HocCommand`). A troca
por `nc.record` corrigiu o problema (commit `8543f00`).

### `ForcaOnline`: força calculada disparo a disparo

- Usa o `ForceModel` do MyoGen com os parâmetros do YAML
  (`tempo_contracao_maximo_ms`, `fator_espalhamento_tempo`, 2048 Hz) só para obter
  os twitches de cada UM.
- Converte para Newtons com o mesmo fator do `configurar_simulacao.py`:
  `forca_minima_N / peak_twitch_forces__unitless[0]`.
- Reamostra cada twitch para o passo da simulação (0,1 ms).
- Para cada disparo lido no laço, o twitch da UM multiplicado pelo ganho é
  somado num buffer de força futura a partir de `t + atraso` (1 ms + condução
  axonal).
- Como o twitch começa em zero e o atraso é ≥ 1 ms, `buffer[k]` está completo
  quando a simulação chega no passo `k`. Por isso a força pode ser lida online sem
  esperar o fim da simulação.
- **Ganho não linear de Fuglevand (1993, eq. 17)**: `g = 1` se `T/ISI ≤ 0,4`;
  senão `g = (Sf(x)/x) / (Sf(0,4)/0,4)`, com `Sf(x) = 1 − exp(−2x³)` e `x = T/ISI`.
  O ISI usado é o **anterior** ao disparo (o único conhecido durante a
  simulação). No primeiro disparo, ISI = ∞ → `g = 1`.

### `ControladorPI`

- Saída = `u_ff + Kp·e + Ki·∫e dt`, saturada em `[0, drive_maximo_pps]`.
- Anti-windup por integração condicional: o integrador só acumula se a saída
  não estiver saturada no mesmo sentido do erro.
- Atualizado a cada passo (dt = 0,1 ms).

### Feedforward

Com `usar_feedforward: true`, um comando com a mesma forma da força-alvo,
escalado para valer `comando_descendente.nivel_platô_pps` no pico da referência
(sem ruído), é somado à saída do PI. O PI só corrige a diferença. Com a
referência trapezoidal isso é o mesmo trapézio de antes. Em malha aberta o
comando é apenas o feedforward + ruído.

O ruído (`comando_descendente.ruido_std`) é sorteado a cada 0,1 ms e somado
depois do controlador, como no script original.

## Parâmetros (bloco `feedback_forca` no YAML)

```yaml
feedback_forca:
  ativo: true                    # false = malha aberta
  kp_pps_por_N: 0.01             # ganho proporcional
  ki_pps_por_N_s: 0.1            # ganho integral
  atraso_feedback_ms: 60.0       # via sensorial + cortical
  usar_feedforward: false        # true soma ao PI um feedforward com a forma da referência
  drive_maximo_pps: 150.0        # saturação do comando
  descarte_transitorio_s: 0.5    # início da onda descartado nas métricas
  referencia: ...                # força-alvo, ver abaixo
```

### Força-alvo (`feedback_forca.referencia`)

O bloco é obrigatório. Para trocar a forma de onda, mude só `tipo`; os
parâmetros de cada tipo ficam no sub-bloco de mesmo nome, então todos podem
ficar guardados no YAML ao mesmo tempo. O perfil tem três trechos:

```
rampa 0 N -> valor inicial da onda (tempo_subida_s)
onda (duracao_s)
rampa valor final da onda -> 0 N (tempo_descida_s)
```

`tempo_subida_s`, `duracao_s` e `tempo_descida_s` no nível de `referencia`
valem para todos os tipos; repetidos dentro do sub-bloco de um tipo, têm
prioridade (ex.: `senoide.duracao_s: 4.0` para caber 2 ciclos de 0,5 Hz).

| `tipo` | Parâmetros | Forma |
|---|---|---|
| `trapezoidal` | `nivel_N` | constante no nível (platô) |
| `senoide` | `media_N`, `amplitude_N`, `frequencia_hz`, `fase_graus` | começa na média, subindo |
| `quadrada` | idem + `ciclo_trabalho` (fração do período no nível alto) | começa no nível alto |
| `triangular` | `media_N`, `amplitude_N`, `frequencia_hz`, `fase_graus` | começa na média, subindo |
| `dente_de_serra` | `media_N`, `amplitude_N`, `frequencia_hz`, `fase_graus` | sobe do mínimo ao máximo a cada período |
| `pontos` | `tempos_s`, `valores_N`, `interpolacao` (`linear` ou `degrau`) | perfil livre; `tempos_s` começa em 0 e o último ponto marca o fim da onda |

![Formas de onda da referência com os exemplos dos YAMLs](diagramas/formas_de_onda_referencia.png)

- As ondas periódicas variam entre `media_N − amplitude_N` e
  `media_N + amplitude_N`. Para não haver força negativa, use
  `media_N ≥ amplitude_N`; se a onda passar de 0 N, o script avisa e corta em 0 N.
- Parâmetro obrigatório ausente ou tipo inválido geram erro com o nome da chave.
- Com alvo variável o CV da força não tem sentido: o script só calcula o CV
  quando a referência é constante na janela de análise. Para os outros tipos,
  use o RMSE e o erro médio.
- O controle em malha fechada é lento (no DPN, ~2 s para chegar a 400 N), então
  frequências acima de ~0,5 Hz ficam bem atrasadas em relação ao alvo com os
  ganhos atuais.

### Por que os ganhos são pequenos

No teste em malha aberta, cada pps de comando rendeu da ordem de 35 N
(≈ 1300 N / 35 pps). Com 60 ms de atraso mais a subida do twitch (~100 ms), a
malha só fica estável com `Kp·35 ≲ 0,5` e `Ki·35·0,16 s ≲ 0,8`. Os valores
atuais (`Kp = 0,01`, `Ki = 0,1`) dão 0,35 e 0,56. Para ajustar: comece só com o
Ki, aumente até a força oscilar e volte um pouco; depois acrescente o Kp.

## Saídas (em `results/`)

| Arquivo | Conteúdo |
|---|---|
| `spike_trains_{condicao}_{modo}[_{tipo}]_seed{N}.pkl` | Block Neo com os disparos dos MNs (mesmo formato do `simular_artigo.py`) |
| `feedback_forca_{condicao}_{modo}[_{tipo}]_seed{N}.csv` | Série a 1 kHz: tempo, força-alvo, força, erro, comando, feedforward |
| `feedback_forca_{condicao}_{modo}[_{tipo}]_seed{N}.png` | Força × alvo (com a janela de análise sombreada), comando, raster dos MNs, erro |
| `historico_feedback_forca.csv` | Uma linha por rodada: referência, ganhos, força média, CV, RMSE e erro médio, comando médio, MNs ativos, taxa média |

`modo` é `malha_fechada` ou `malha_aberta`. `_{tipo}` é o tipo da referência e
só aparece quando ele não é `trapezoidal` (os nomes do trapézio continuam os de
antes). No histórico, `forca_alvo_N` é o pico da referência.

As métricas (colunas `*_plato_*`) são calculadas na janela de análise: o
trecho da onda (o platô, no trapézio) sem os primeiros
`descarte_transitorio_s`. Se o histórico antigo tiver menos colunas, ele é
reescrito com as colunas novas vazias nas linhas antigas.

## Resultados

### Malha aberta (primeiro teste)

Condição Normal, seed 1, trapézio encurtado (0,5 s + 1,5 s + 0,5 s), 35 pps de
feedforward:

| Métrica | Valor |
|---|---|
| MNs ativos | 250 / 250 |
| Taxa média de disparo | 26,0 Hz |
| Força média no platô | ≈ 1309 N |
| CV da força no platô | 6,5 % |
| Comando médio no platô | 35,0 pps |

### Malha fechada (calibração do PI)

Seed 1, trapézio de 400 N (1 s + 3 s + 1 s), atraso de 60 ms, sem feedforward
(`historico_feedback_forca.csv`, 08/12/2026):

| Condição | Kp | Ki | Força média (N) | CV (%) | RMSE (N) | Comando médio (pps) | MNs ativos | Taxa média (Hz) |
|---|---|---|---|---|---|---|---|---|
| Normal | 0,005 | 0 | 3,8 | 138,7 | 396,3 | 2,0 | 147 | 0,67 |
| Normal | 0,05 | 0 | 228,8 | 53,0 | 209,8 | 8,9 | 229 | 6,61 |
| Normal | 0,01 | 0,1 | 389,5 | 6,3 | 26,7 | 13,4 | 226 | 10,13 |
| DPN | 0,01 | 0,1 | 357,9 | 11,0 | 57,6 | 32,4 | 196 | 14,03 |

- Só com o ganho proporcional a força ficou longe do alvo. Com o integral
  (`Kp = 0,01`, `Ki = 0,1`, valores atuais do YAML) o Normal chegou a ~390 N.
- Para quase a mesma força, o DPN precisou de ~2,4× mais comando (32,4 contra
  13,4 pps), com menos MNs ativos e taxa de disparo maior. A razão força/comando
  cai de ~29 N/pps (Normal) para ~11 N/pps (DPN).
- Por isso, com os mesmos ganhos, a malha do DPN é mais lenta: a força só se
  aproxima de 400 N perto do fim do platô. A força média abaixo do alvo e parte
  do CV e do RMSE do DPN vêm dessa subida lenta, não de flutuação.

Primeiro teste com alvo variável (09/12/2026): DPN, senoide 300 ± 100 N a
0,5 Hz, mesmos ganhos. Força média 275,8 N (alvo médio na janela 290,9 N), RMSE 68,9 N,
erro médio 15,1 N, comando médio 27,3 pps.

## O que falta resolver

### 1. Calibração da força-alvo

- O comentário do YAML diz que 35 pps ≈ 30% CVM, mas neste modelo 35 pps
  recruta **todos** os 250 MNs e gera ~1300 N. Não corresponde a 30% CVM.
- Falta medir a CVM do modelo (rodar em malha aberta com comando alto e pegar a
  força máxima) e definir a força-alvo (`referencia.trapezoidal.nivel_N`, ou
  `media_N` nas ondas periódicas) como fração dela, igual para Normal e DPN.
- O mesmo vale para o DPN em malha aberta (28,7 pps): não foi testado.

### 2. Ajuste da malha fechada

- Feito: bloco `feedback_forca` nos dois YAMLs e PI calibrado no Normal
  (`Kp = 0,01`, `Ki = 0,1`), só com a seed 1.
- Decidir se os ganhos devem ser iguais nas duas condições (mesmo "córtex") ou
  ajustados para cada uma. Com os ganhos atuais o DPN demora a chegar ao alvo
  (ver resultados).
- Rodar as outras seeds (`--todas`).
- Decidir entre PI puro (`usar_feedforward: false`) e feedforward + correção.

### 3. Integração com o HD-sEMG

O `simular_hd_semg.py` procura `spike_trains_{condicao}_seed{N}.pkl`. Este
script salva com o sufixo do modo e, fora do trapézio, do tipo da referência
(`..._malha_fechada[_{tipo}]_seed{N}.pkl`) para não sobrescrever outros
resultados. Falta uma opção no `simular_hd_semg.py` para escolher esse arquivo.

### 4. Diferença em relação ao `ForceModel.generate_force` (offline)

A força online não vai bater exatamente com a do `ForceModel`:

- No offline, `get_gain_vectorized(ipi, contraction_times__samples)` divide o
  tempo de contração em amostras de **2048 Hz** pelo ISI em amostras do spike
  train (**10 kHz**). A taxa normalizada `T/ISI` sai ~4,9× menor, e o ganho não
  linear quase não atua. Na versão online as duas grandezas estão em segundos.
- No offline, o ISI usado num disparo combina o intervalo anterior e o
  seguinte. Online só existe o anterior.

Para validar, comparar a força online com a offline nos mesmos spikes, sabendo
que a diferença do ganho vai aparecer.

### 5. Observações a investigar

- **Sincronia forte:** o raster mostra os MNs disparando em faixas verticais,
  quase todos juntos, em malha aberta e em malha fechada. Isso vem da rede
  DD → aMN e já existiria no `simular_artigo.py`. Afeta a ondulação da força e
  o CV.
- **Força não estacionária no platô:** em malha aberta, a força subiu até
  ~1800 N no fim da rampa e foi caindo até ~1250 N ao longo do platô. Parte do
  CV de 6,5 % é essa deriva, não flutuação.

### 6. Possíveis extensões

- Feedback mais realista: hoje o córtex recebe a força exata, só atrasada.
  Pode-se acrescentar ruído sensorial, filtro passa-baixas ou usar o modelo de
  órgão tendinoso de Golgi do MyoGen
  (`myogen.simulator.neuron.proprioception.golgi`).
- Alternativa ao Fuglevand: o `HillModel` do MyoGen (usado no exemplo 11) também
  aceita disparos online e inclui comprimento e velocidade do músculo.
