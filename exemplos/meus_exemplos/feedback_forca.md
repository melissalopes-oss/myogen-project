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
# malha fechada (exige o bloco feedback_forca no YAML, ver abaixo)
uv run python exemplos/meus_exemplos/simular_feedback_forca.py settings/parametros_normal.yaml 1

# malha aberta, com a força calculada online (útil para calibrar)
uv run python exemplos/meus_exemplos/simular_feedback_forca.py settings/parametros_normal.yaml 1 --malha-aberta

# opções: [seed | --todas] [--sem-janela] [--malha-aberta]
```

## Como funciona

A simulação usa as mesmas populações e conexões do `simular_artigo.py`
(DD → aMN com p = 0,5 e 0,15 uS; limiares de recrutamento iguais). O que muda
é o laço principal, que a cada passo de 0,1 ms faz:

1. lê a força "sentida" pelo córtex: `F(t − atraso_feedback_ms)`;
2. calcula o erro em relação à referência trapezoidal em N;
3. calcula o comando com o PI, soma o ruído e limita a `[0, drive_maximo_pps]`;
4. entrega o comando aos neurônios corticoespinhais (`dd_cell.integrate(u)`);
5. avança o NEURON (`h.fadvance()`).

### `ForcaOnline`: força calculada disparo a disparo

- Usa o `ForceModel` do MyoGen com os parâmetros do YAML
  (`tempo_contracao_maximo_ms`, `fator_espalhamento_tempo`, 2048 Hz) só para obter
  os twitches de cada UM.
- Converte para Newtons com o mesmo fator do `configurar_simulacao.py`:
  `forca_minima_N / peak_twitch_forces__unitless[0]`.
- Reamostra cada twitch para o passo da simulação (0,1 ms).
- Cada disparo de motoneurônio chega por `network.connect_to_muscle(...)`
  (callback do MyoGen, que já passa o atraso `1 ms + condução axonal`). O twitch
  multiplicado pelo ganho é somado num buffer de força futura a partir de
  `t + atraso`.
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

Com `usar_feedforward: true`, o trapézio de `comando_descendente.nivel_platô_pps`
(sem ruído) é somado à saída do PI. O PI só corrige a diferença. Em malha aberta
o comando é apenas o feedforward + ruído, igual ao `simular_artigo.py`.

O ruído (`comando_descendente.ruido_std`) é sorteado a cada 0,1 ms e somado
depois do controlador, como no script original.

## Parâmetros (bloco `feedback_forca` no YAML)

Os tempos de subida/platô/descida vêm de `comando_descendente`. Valores abaixo
são **ponto de partida, não testados**:

```yaml
feedback_forca:
  ativo: true                # false = malha aberta
  forca_alvo_N: 400.0        # força-alvo no platô (N)
  kp_pps_por_N: 0.005        # ganho proporcional
  ki_pps_por_N_s: 0.1        # ganho integral
  atraso_feedback_ms: 40.0   # via sensorial + cortical
  usar_feedforward: false    # true soma o trapézio de nivel_platô_pps ao PI
  drive_maximo_pps: 150.0    # saturação do comando
```

Se o bloco não existir, o script usa padrões internos (`forca_alvo_N = 20`,
`Kp = 1`, `Ki = 10`), que **não fazem sentido** para este modelo (ver
calibração abaixo).

Por que ganhos pequenos: no teste, cada pps de comando rendeu da ordem de 35 N
(≈ 1300 N / 35 pps). Com 40 ms de atraso mais a subida do twitch (~100 ms), a
malha só fica estável com `Kp·35 ≲ 0,5` e `Ki·35·0,14 s ≲ 0,8`. Para ajustar:
comece só com o Ki, aumente até a força oscilar e volte um pouco; depois
acrescente o Kp.

## Saídas (em `results/`)

| Arquivo | Conteúdo |
|---|---|
| `spike_trains_{condicao}_{modo}_seed{N}.pkl` | Block Neo com os disparos dos MNs (mesmo formato do `simular_artigo.py`) |
| `feedback_forca_{condicao}_{modo}_seed{N}.csv` | Série a 1 kHz: tempo, força-alvo, força, erro, comando, feedforward |
| `feedback_forca_{condicao}_{modo}_seed{N}.png` | Força × alvo, comando, raster dos MNs, erro |
| `historico_feedback_forca.csv` | Uma linha por rodada: ganhos, força média, CV e RMSE no platô, comando médio, MNs ativos, taxa média |

`modo` é `malha_fechada` ou `malha_aberta`. As métricas do platô descartam os
primeiros 0,5 s do platô (transitório).

## Resultado do único teste feito

Condição Normal, seed 1, trapézio encurtado (0,5 s + 1,5 s + 0,5 s), **malha
aberta**, 35 pps de feedforward:

| Métrica | Valor |
|---|---|
| MNs ativos | 250 / 250 |
| Taxa média de disparo | 26,0 Hz |
| Força média no platô | ≈ 1309 N |
| CV da força no platô | 6,5 % |
| Comando médio no platô | 35,0 pps |

O pipeline completo funcionou: força online calculada, spikes, CSV, figura e
histórico salvos. A malha fechada **ainda não foi rodada**.

## O que falta resolver

### 1. Crash do NEURON ao sair (prioridade alta)

Depois de salvar todos os arquivos, o processo terminou com *segmentation
fault* dentro do NEURON (`PreSyn::~PreSyn` → `HocCommand::~HocCommand`), na
destruição das NetCons que chamam a função Python do `connect_to_muscle`.

- Rodando uma seed só, nada se perde (o crash é depois de salvar).
- Com `--todas`, o `gc.collect()` entre seeds pode destruir os objetos da rodada
  anterior e derrubar o lote no meio.
- **Correção proposta:** não usar callback Python. Gravar os disparos dos MNs
  em vetores do NEURON (`nc.record(tvec, idvec, i)`), ler as entradas novas a
  cada passo e chamar `forca.adicionar_disparo(i, t, atraso_axonal_i)` no próprio
  laço. O atraso axonal de cada célula está em `cell.axon_delay__ms`.

### 2. Calibração da força-alvo

- O comentário do YAML diz que 35 pps ≈ 30% CVM, mas neste modelo 35 pps
  recruta **todos** os 250 MNs e gera ~1300 N. Não corresponde a 30% CVM.
- Falta medir a CVM do modelo (rodar em malha aberta com comando alto e pegar a
  força máxima) e definir `forca_alvo_N` como fração dela, igual para Normal e
  DPN.
- O mesmo vale para o DPN (28,7 pps): não foi testado.

### 3. Testar e ajustar a malha fechada

- Adicionar o bloco `feedback_forca` em `parametros_normal.yaml` e
  `parametros_dpn.yaml` (ainda não está lá).
- Rodar e ajustar Kp e Ki. O ganho da planta (N por pps) muda muito com o nível
  de recrutamento, então os valores acima podem não servir.
- Decidir entre PI puro (`usar_feedforward: false`) e feedforward + correção.

### 4. Integração com o HD-sEMG

O `simular_hd_semg.py` procura `spike_trains_{condicao}_seed{N}.pkl`. O novo
script salva com o sufixo do modo (`..._malha_fechada_seed{N}.pkl`) para não
sobrescrever os resultados de malha aberta. Falta uma opção no
`simular_hd_semg.py` para escolher esse arquivo.

### 5. Diferença em relação ao `ForceModel.generate_force` (offline)

A força online não vai bater exatamente com a do `ForceModel`:

- No offline, `get_gain_vectorized(ipi, contraction_times__samples)` divide o
  tempo de contração em amostras de **2048 Hz** pelo ISI em amostras do spike
  train (**10 kHz**). A taxa normalizada `T/ISI` sai ~4,9× menor, e o ganho não
  linear quase não atua. Na versão online as duas grandezas estão em segundos.
- No offline, o ISI usado num disparo combina o intervalo anterior e o
  seguinte. Online só existe o anterior.

Para validar, comparar a força online com a offline nos mesmos spikes, sabendo
que a diferença do ganho vai aparecer.

### 6. Observações do teste a investigar

- **Sincronia forte:** o raster mostra os MNs disparando em faixas verticais
  (~25 Hz), quase todos juntos. Isso vem da rede DD → aMN e já existiria no
  `simular_artigo.py`. Afeta a ondulação da força e o CV.
- **Força não estacionária no platô:** em malha aberta, a força subiu até
  ~1800 N no fim da rampa e foi caindo até ~1250 N ao longo do platô. Parte do
  CV de 6,5 % é essa deriva, não flutuação.

### 7. Possíveis extensões

- Feedback mais realista: hoje o córtex recebe a força exata, só atrasada.
  Pode-se acrescentar ruído sensorial, filtro passa-baixas ou usar o modelo de
  órgão tendinoso de Golgi do MyoGen
  (`myogen.simulator.neuron.proprioception.golgi`).
- Alvos não trapezoidais (senoide, degraus) para avaliar o rastreamento.
- Alternativa ao Fuglevand: o `HillModel` do MyoGen (usado no exemplo 11) também
  aceita disparos online e inclui comprimento e velocidade do músculo.
