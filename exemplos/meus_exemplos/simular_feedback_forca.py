"""
Simulação em MALHA FECHADA: o comando descendente é calculado a partir do
feedback da força muscular.

A cada passo de integração (dt = 0,1 ms):

    1. Cada disparo de motoneurônio soma um twitch (modelo de Fuglevand 1993,
       mesmos parâmetros do ForceModel) num buffer de força -> força online.
    2. O "córtex" enxerga a força com um atraso (via sensorial + cortical).
    3. Erro e(t) = F_alvo(t) - F(t - atraso).
    4. Comando descendente (pps) = feedforward(t) + Kp*e(t) + Ki*∫e dt  (+ ruído),
       limitado a [0, drive_maximo_pps], com anti-windup no integrador.
    5. O comando alimenta os neurônios corticoespinhais (DescendingDrive__Pool).

Parâmetros no bloco `feedback_forca` do YAML. A força-alvo F_alvo(t) é definida em
`feedback_forca.referencia`: trapezoidal, senoide, quadrada, triangular,
dente_de_serra ou pontos (perfil livre, linear ou em degraus). Para trocar a forma
de onda basta mudar `referencia.tipo`; os parâmetros de cada tipo ficam no
sub-bloco de mesmo nome. Os spike trains são salvos no mesmo formato do
simular_artigo.py (podem alimentar o simular_hd_semg.py).

Uso:
    uv run python exemplos/meus_exemplos/simular_feedback_forca.py settings/parametros_normal.yaml
    uv run python exemplos/meus_exemplos/simular_feedback_forca.py settings/parametros_dpn.yaml 2 --sem-janela
    ... [seed | --todas] [--sem-janela] [--malha-aberta]
"""

import csv
import gc
import itertools
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import quantities as pq
import yaml
from matplotlib import pyplot as plt
from neo import Block, Segment, SpikeTrain
from neuron import h
from tqdm import tqdm

from myogen import get_random_generator, set_random_seed, simulator
from myogen.simulator.core.force.force_model import ForceModel
from myogen.simulator.neuron import Network
from myogen.simulator.neuron.populations import AlphaMN__Pool, DescendingDrive__Pool
from myogen.utils.nmodl import load_nmodl_mechanisms

plt.style.use("fivethirtyeight")

# Constante do ganho não linear de Fuglevand (taxa normalizada T/ISI = 0,4)
_SF_04 = (1.0 - np.exp(-2.0 * 0.4**3)) / 0.4


def carregar_parametros(caminho_yaml: str) -> dict:
    """Lê os parâmetros do arquivo YAML."""
    with open(caminho_yaml, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


TIPOS_PERIODICOS = ("senoide", "quadrada", "triangular", "dente_de_serra")
TIPOS_REFERENCIA = ("trapezoidal", *TIPOS_PERIODICOS, "pontos")


def _obrigatorio(params: dict, chave: str, tipo: str) -> float:
    if chave not in params:
        raise ValueError(
            f"feedback_forca.referencia: o tipo '{tipo}' exige '{chave}' "
            f"(no bloco referencia ou no sub-bloco referencia.{tipo})"
        )
    return params[chave]


def _onda_unitaria(tipo: str, tau_s: np.ndarray, params: dict) -> np.ndarray:
    """Onda periódica entre -1 e +1. Fase 0: senoide/triangular começam em 0 subindo,
    quadrada começa no nível alto, dente de serra começa no mínimo."""
    freq_hz = float(_obrigatorio(params, "frequencia_hz", tipo))
    fase = np.mod(freq_hz * tau_s + float(params.get("fase_graus", 0.0)) / 360.0, 1.0)
    if tipo == "senoide":
        return np.sin(2 * np.pi * fase)
    if tipo == "quadrada":
        ciclo = float(params.get("ciclo_trabalho", 0.5))
        if not 0.0 < ciclo < 1.0:
            raise ValueError("feedback_forca.referencia.quadrada.ciclo_trabalho deve estar entre 0 e 1")
        return np.where(fase < ciclo, 1.0, -1.0)
    if tipo == "triangular":
        return (2.0 / np.pi) * np.arcsin(np.sin(2 * np.pi * fase))
    return 2.0 * fase - 1.0  # dente_de_serra


def gerar_referencia(cfg_ref: dict, dt_s: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Gera a força-alvo (N) a partir do bloco `feedback_forca.referencia` do YAML.

    O perfil tem três trechos: rampa de 0 N até o valor inicial da onda
    (tempo_subida_s), a onda em si (duracao_s) e rampa do valor final até 0 N
    (tempo_descida_s). Os parâmetros do sub-bloco com o nome do tipo têm
    prioridade sobre os do bloco `referencia`.

    Retorna (tempo_s, forca_ref_N, info), com info contendo tipo, descrição e o
    intervalo [t_inicio_onda_s, t_fim_onda_s).
    """
    if not cfg_ref or "tipo" not in cfg_ref:
        raise ValueError("Defina feedback_forca.referencia.tipo no YAML")
    tipo = str(cfg_ref["tipo"]).lower()
    if tipo not in TIPOS_REFERENCIA:
        raise ValueError(f"referencia.tipo '{tipo}' inválido. Opções: {', '.join(TIPOS_REFERENCIA)}")

    comuns = {k: v for k, v in cfg_ref.items() if not isinstance(v, dict)}
    params = {**comuns, **(cfg_ref.get(tipo) or {})}

    t_subida = float(params.get("tempo_subida_s", 0.0))
    t_descida = float(params.get("tempo_descida_s", 0.0))

    if tipo == "pontos":
        tempos = np.asarray(_obrigatorio(params, "tempos_s", tipo), dtype=float)
        valores = np.asarray(_obrigatorio(params, "valores_N", tipo), dtype=float)
        if tempos.size != valores.size or tempos.size < 2:
            raise ValueError("referencia.pontos: tempos_s e valores_N precisam ter o mesmo tamanho (>= 2)")
        if tempos[0] != 0.0 or np.any(np.diff(tempos) < 0):
            raise ValueError("referencia.pontos: tempos_s deve começar em 0 e ser não decrescente")
        duracao = float(tempos[-1])
        interpolacao = str(params.get("interpolacao", "linear")).lower()
        if interpolacao not in ("linear", "degrau"):
            raise ValueError("referencia.pontos.interpolacao deve ser 'linear' ou 'degrau'")

        def onda(tau):
            if interpolacao == "linear":
                return np.interp(tau, tempos, valores)
            # degrau: mantém o valor do último ponto até o próximo
            idx = np.searchsorted(tempos, tau, side="right") - 1
            return valores[np.clip(idx, 0, valores.size - 1)]

        descricao = f"pontos ({interpolacao}, {tempos.size} pontos)"
    else:
        duracao = float(_obrigatorio(params, "duracao_s", tipo))
        if tipo == "trapezoidal":
            nivel = float(_obrigatorio(params, "nivel_N", tipo))

            def onda(tau):
                return np.full_like(tau, nivel)

            descricao = f"trapezoidal {nivel:g} N"
        else:
            media = float(_obrigatorio(params, "media_N", tipo))
            amplitude = float(_obrigatorio(params, "amplitude_N", tipo))
            freq_hz = float(_obrigatorio(params, "frequencia_hz", tipo))

            def onda(tau):
                return media + amplitude * _onda_unitaria(tipo, tau, params)

            descricao = f"{tipo} {media:g} ± {amplitude:g} N, {freq_hz:g} Hz"
            if tipo == "quadrada":
                descricao += f", ciclo {float(params.get('ciclo_trabalho', 0.5)):g}"

    duracao_total = t_subida + duracao + t_descida
    n_passos = int(round(duracao_total / dt_s))
    time_s = np.arange(n_passos) * dt_s

    t_fim_onda = t_subida + duracao
    forca_ref = np.zeros(n_passos)
    m_subida = time_s < t_subida
    m_onda = (time_s >= t_subida) & (time_s < t_fim_onda)
    m_descida = time_s >= t_fim_onda
    v_inicio = float(onda(np.array([0.0]))[0])
    forca_ref[m_subida] = v_inicio * time_s[m_subida] / t_subida if t_subida > 0 else 0.0
    forca_ref[m_onda] = onda(time_s[m_onda] - t_subida)
    # A descida parte da última amostra da onda (evita salto no início de um novo período)
    v_fim = float(forca_ref[m_onda][-1]) if np.any(m_onda) else v_inicio
    if t_descida > 0:
        forca_ref[m_descida] = v_fim * (1.0 - (time_s[m_descida] - t_fim_onda) / t_descida)

    if np.any(forca_ref < 0):
        print(
            f"[AVISO] A referência '{descricao}' tem valores negativos "
            f"(mínimo {forca_ref.min():.1f} N); cortados em 0 N. Aumente media_N ou reduza amplitude_N."
        )
        forca_ref = np.clip(forca_ref, 0.0, None)

    info = {
        "tipo": tipo,
        "descricao": descricao,
        "t_inicio_onda_s": t_subida,
        "t_fim_onda_s": t_fim_onda,
    }
    return time_s, forca_ref, info


class ForcaOnline:
    """
    Modelo de força de Fuglevand (1993) calculado de forma causal, disparo a disparo.

    Usa os twitches do ForceModel do MyoGen (convertidos para N e reamostrados para o
    passo da simulação). Quando a UM i dispara em t, o twitch g_i * f_i(t) é somado no
    buffer a partir de t + atraso axonal; como o twitch começa em zero, buffer[k] já
    está completo quando a simulação chega no passo k.

    O ganho g_i usa o ISI anterior (t - t_disparo_anterior), que é a única
    informação disponível online. Aqui T e ISI estão ambos em segundos.
    """

    def __init__(self, force_model: ForceModel, dt_ms: float, n_passos: int, fator_N: float):
        fs_hz = float(force_model.recording_frequency__Hz.rescale(pq.Hz).magnitude)
        dt_s = dt_ms / 1000.0

        self.dt_ms = dt_ms
        self.tempo_contracao_s = force_model.contraction_times__samples / fs_hz
        self.twitches_N = []
        for twitch in force_model.twitch_list:
            t_orig = np.arange(len(twitch)) / fs_hz
            t_novo = np.arange(0.0, t_orig[-1], dt_s)
            self.twitches_N.append(np.interp(t_novo, t_orig, twitch) * fator_N)

        self.n_passos = n_passos
        self.buffer = np.zeros(n_passos + max(len(tw) for tw in self.twitches_N) + 1)
        self.ultimo_disparo_s = np.full(len(self.twitches_N), -np.inf)

    def ganho(self, i: int, isi_s: float) -> float:
        """Ganho não linear de Fuglevand (eq. 17) em função da taxa normalizada T/ISI."""
        taxa_norm = self.tempo_contracao_s[i] / isi_s
        if taxa_norm <= 0.4:
            return 1.0
        return ((1.0 - np.exp(-2.0 * taxa_norm**3)) / taxa_norm) / _SF_04

    def adicionar_disparo(self, i: int, t_ms: float, atraso_ms: float) -> None:
        t_s = t_ms / 1000.0
        g = self.ganho(i, t_s - self.ultimo_disparo_s[i])
        self.ultimo_disparo_s[i] = t_s

        inicio = int(round((t_ms + atraso_ms) / self.dt_ms))
        if inicio >= self.n_passos:
            return
        twitch = self.twitches_N[i]
        self.buffer[inicio : inicio + len(twitch)] += g * twitch

    def forca(self, k: int) -> float:
        return self.buffer[k] if k >= 0 else 0.0

    @property
    def serie(self) -> np.ndarray:
        return self.buffer[: self.n_passos]


class ControladorPI:
    """PI com feedforward, saturação e anti-windup (integração condicional)."""

    def __init__(self, kp: float, ki: float, dt_s: float, u_min: float, u_max: float):
        self.kp = kp
        self.ki = ki
        self.dt_s = dt_s
        self.u_min = u_min
        self.u_max = u_max
        self.integral = 0.0

    def atualizar(self, erro: float, u_ff: float) -> float:
        integral_nova = self.integral + erro * self.dt_s
        u = u_ff + self.kp * erro + self.ki * integral_nova
        saturado_alto = u > self.u_max and erro > 0
        saturado_baixo = u < self.u_min and erro < 0
        if not (saturado_alto or saturado_baixo):
            self.integral = integral_nova
        u = u_ff + self.kp * erro + self.ki * self.integral
        return min(max(u, self.u_min), self.u_max)


def registrar_resumo_csv(caminho_csv: Path, dados: dict) -> None:
    """Acrescenta uma linha ao histórico de simulações em malha fechada.

    Se o cabeçalho do arquivo existente for diferente (colunas novas), o arquivo é
    reescrito com a união das colunas, deixando vazias as que faltam nas linhas antigas.
    """
    if caminho_csv.exists():
        with open(caminho_csv, "r", newline="", encoding="utf-8") as f:
            cabecalho = next(csv.reader(f), [])
        if cabecalho != list(dados.keys()):
            antigo = pd.read_csv(caminho_csv, dtype=str, keep_default_na=False)
            colunas = list(dados.keys()) + [c for c in antigo.columns if c not in dados]
            novo = pd.concat([antigo, pd.DataFrame([dados]).astype(str)], ignore_index=True)
            novo.reindex(columns=colunas).fillna("").to_csv(caminho_csv, index=False)
            return

    arquivo_existe = caminho_csv.exists()
    with open(caminho_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dados.keys()))
        if not arquivo_existe:
            writer.writeheader()
        writer.writerow(dados)


def executar_rodada_feedback(
    parametros: dict,
    seed: int,
    save_path: Path,
    malha_fechada: bool,
    mostrar_janela: bool,
) -> None:
    condicao_nome = parametros["condicao"]
    cfg_cmd = parametros.get("comando_descendente", {})
    cfg_fb = parametros.get("feedback_forca", {})
    modo = "malha_fechada" if malha_fechada else "malha_aberta"

    print(f"\n{'=' * 60}")
    print(f"Feedback de força | {condicao_nome} | Seed: {seed} | Modo: {modo}")
    print(f"{'=' * 60}")

    set_random_seed(seed)
    np.random.seed(seed)

    # 1. Tempo, referência de força e feedforward
    timestep = 0.1 * pq.ms
    dt_ms = float(timestep.magnitude)
    dt_s = dt_ms / 1000.0

    time_s, forca_ref, info_ref = gerar_referencia(cfg_fb.get("referencia"), dt_s)
    n_passos = len(time_s)
    duracao_s = n_passos * dt_s
    forca_pico_N = float(forca_ref.max())

    # Feedforward com a forma da referência, escalado para valer nivel_platô_pps no pico
    nivel_ff = float(cfg_cmd.get("nivel_platô_pps", cfg_cmd.get("nivel_plato_pps", 35.0)))
    usar_ff = bool(cfg_fb.get("usar_feedforward", True)) or not malha_fechada
    drive_ff = (
        nivel_ff * forca_ref / forca_pico_N
        if usar_ff and forca_pico_N > 0
        else np.zeros(n_passos)
    )
    ruido = get_random_generator().normal(0.0, float(cfg_cmd.get("ruido_std", 1.0)), n_passos)

    kp = float(cfg_fb.get("kp_pps_por_N", 0.005))
    ki = float(cfg_fb.get("ki_pps_por_N_s", 0.0))
    atraso_fb_ms = float(cfg_fb.get("atraso_feedback_ms", 60.0))
    atraso_passos = int(round(atraso_fb_ms / dt_ms))
    drive_max = float(cfg_fb.get("drive_maximo_pps", 150.0))
    controlador = ControladorPI(kp, ki, dt_s, u_min=0.0, u_max=drive_max)

    print(f"   Referência: {info_ref['descricao']} | Duração: {duracao_s:.2f} s")
    print(f"   Força-alvo de pico: {forca_pico_N:.2f} N | Feedforward: {nivel_ff if usar_ff else 0:.1f} pps")
    if malha_fechada:
        print(f"   PI: Kp={kp} pps/N, Ki={ki} pps/(N.s) | Atraso do feedback: {atraso_fb_ms} ms")

    # 2. Populações (iguais ao simular_artigo.py)
    razao_recrutamento = parametros["forca_maxima_N"] / parametros["forca_minima_N"]
    recruitment_thresholds, _ = simulator.RecruitmentThresholds(
        N=parametros["numero_motoneuronios"],
        recruitment_range__ratio=razao_recrutamento,
        mode="combined",
        deluca__slope=5,
    )
    motor_neuron_pool = AlphaMN__Pool(
        recruitment_thresholds__array=recruitment_thresholds,
        axon_velocities=(
            parametros["velocidade_conducao_minima_m_s"],
            parametros["velocidade_conducao_maxima_m_s"],
        ),
    )
    h.secondorder = 2
    n_dd = parametros["numero_neuronios_corticoespinhais"]
    descending_drive_pool = DescendingDrive__Pool(
        n=n_dd,
        process_type="poisson",
        timestep__ms=timestep,
        poisson_batch_size=n_dd,
    )

    # 3. Modelo de força online (mesmos parâmetros do configurar_simulacao.py)
    force_model = ForceModel(
        recruitment_thresholds=recruitment_thresholds,
        recording_frequency__Hz=2048 * pq.Hz,
        longest_duration_rise_time__ms=parametros["tempo_contracao_maximo_ms"] * pq.ms,
        contraction_time_range_factor=parametros["fator_espalhamento_tempo"],
    )
    fator_N = parametros["forca_minima_N"] / force_model.peak_twitch_forces__unitless[0]
    forca = ForcaOnline(force_model, dt_ms=dt_ms, n_passos=n_passos, fator_N=fator_N)

    # 4. Rede: DD -> aMN, e gravação direta em vetores do NEURON (sem callback Python)
    network = Network({"DD": descending_drive_pool, "aMN": motor_neuron_pool})
    network.connect(source="DD", target="aMN", probability=0.5, weight__uS=0.15 * pq.uS)
    network.connect_from_external(source="cortical_input", target="DD", weight__uS=1.0 * pq.uS)
    dd_netcons = network.get_netcons("cortical_input", "DD")

    # Atraso neuromuscular = 1 ms sináptico + atraso axonal (mesma regra do MyoGen)
    atrasos_ms = [1.0 + float(cell.axon_delay__ms.magnitude) for cell in motor_neuron_pool]
    tvec_mn = h.Vector()
    idvec_mn = h.Vector()
    mn_netcons = []
    for i, cell in enumerate(motor_neuron_pool):
        nc = h.NetCon(cell.soma(0.5)._ref_v, None, sec=cell.soma)
        nc.threshold = 50
        nc.record(tvec_mn, idvec_mn, i)
        mn_netcons.append(nc)
    mn_spike_times = [[] for _ in range(len(motor_neuron_pool))]
    ultimo_spike_idx = 0

    # 5. Simulação com o laço de controle
    h.load_file("stdrun.hoc")
    h.dt = dt_ms
    h.tstop = duracao_s * 1000.0

    for section, voltage in itertools.chain.from_iterable(
        zip(*pool.get_initialization_data()) for pool in [motor_neuron_pool, descending_drive_pool]
    ):
        section.v = voltage
    h.finitialize()

    drive = np.zeros(n_passos)
    erro_hist = np.zeros(n_passos)

    with tqdm(total=n_passos, desc=f"{condicao_nome} seed {seed} ({modo})", unit="passo") as pbar:
        for k in range(n_passos):
            forca_sentida = forca.forca(k - atraso_passos)
            erro = forca_ref[k] - forca_sentida

            if malha_fechada:
                u = controlador.atualizar(erro, drive_ff[k])
            else:
                u = drive_ff[k]
            u = min(max(u + ruido[k], 0.0), drive_max)

            drive[k] = u
            erro_hist[k] = erro

            for dd_cell in descending_drive_pool:
                if dd_cell.integrate(u):
                    t_evento = h.t + 1
                    if t_evento < h.tstop:
                        dd_netcons[dd_cell.pool__ID].event(t_evento)

            h.fadvance()

            n_spikes = len(tvec_mn)
            while ultimo_spike_idx < n_spikes:
                i_mn = int(idvec_mn[ultimo_spike_idx])
                t_spk = float(tvec_mn[ultimo_spike_idx])
                forca.adicionar_disparo(i_mn, t_spk, atrasos_ms[i_mn])
                mn_spike_times[i_mn].append(t_spk)
                ultimo_spike_idx += 1

            pbar.update(1)

    forca_N = forca.serie.copy()
    mn_netcons.clear()

    # 6. Spike trains (mesmo formato do simular_artigo.py)
    simulation_time = duracao_s * pq.s
    spike_train_block = Block(name=f"Spike Trains - {condicao_nome} - {modo} - Seed {seed}")
    mn_segment = Segment(name="Motor Neurons")
    mn_segment.spiketrains = [
        SpikeTrain(
            (np.array(spk_times) * pq.ms).rescale(pq.s),
            t_stop=simulation_time,
            sampling_rate=(1 / timestep).rescale(pq.Hz),
            sampling_period=timestep,
            name=f"MN_{i}",
        )
        for i, spk_times in enumerate(mn_spike_times)
    ]
    spike_train_block.segments.append(mn_segment)

    # O tipo da referência entra no nome (exceto no trapézio, para manter os nomes antigos)
    rotulo_ref = "" if info_ref["tipo"] == "trapezoidal" else f"_{info_ref['tipo']}"
    sufixo = f"{condicao_nome.lower()}_{modo}{rotulo_ref}_seed{seed}"
    arquivo_spikes = f"spike_trains_{sufixo}.pkl"
    joblib.dump(spike_train_block, save_path / arquivo_spikes)

    passo_csv = int(round(1.0 / dt_ms))  # salva a 1 kHz
    arquivo_series = f"feedback_forca_{sufixo}.csv"
    pd.DataFrame(
        {
            "tempo_s": time_s[::passo_csv],
            "forca_alvo_N": forca_ref[::passo_csv],
            "forca_N": forca_N[::passo_csv],
            "erro_N": erro_hist[::passo_csv],
            "drive_pps": drive[::passo_csv],
            "drive_feedforward_pps": drive_ff[::passo_csv],
        }
    ).to_csv(save_path / arquivo_series, index=False, float_format="%.5f")

    # 7. Métricas na janela de análise: trecho da onda (platô, no trapézio), sem o
    #    transitório inicial de descarte_transitorio_s
    t_ini_onda = info_ref["t_inicio_onda_s"]
    t_fim_onda = info_ref["t_fim_onda_s"]
    descarte_s = float(cfg_fb.get("descarte_transitorio_s", 0.5))
    inicio_janela = t_ini_onda + min(descarte_s, (t_fim_onda - t_ini_onda) / 2)
    janela = (time_s >= inicio_janela) & (time_s < t_fim_onda)
    forca_plato = forca_N[janela]
    erro_plato = forca_ref[janela] - forca_plato
    forca_media = float(np.mean(forca_plato))
    rmse = float(np.sqrt(np.mean(erro_plato**2)))
    erro_medio = float(np.mean(erro_plato))
    drive_medio = float(np.mean(drive[janela]))
    # CV da força só faz sentido com alvo constante; com alvo variável use o RMSE
    ref_constante = np.ptp(forca_ref[janela]) < 1e-9
    cv_forca = (
        float(np.std(forca_plato) / forca_media * 100)
        if ref_constante and forca_media > 0
        else float("nan")
    )

    mn_ativos = [st for st in mn_segment.spiketrains if len(st) > 0]
    taxa_media = float(np.mean([len(st) / duracao_s for st in mn_ativos])) if mn_ativos else 0.0

    alvo_medio = float(np.mean(forca_ref[janela]))
    print(f"\n[RESULTADO] Janela de análise: {inicio_janela:.2f}–{t_fim_onda:.2f} s")
    print(f"[RESULTADO] Força média: {forca_media:.2f} N (alvo médio {alvo_medio:.2f} N)")
    texto_cv = f"CV da força: {cv_forca:.2f} % | " if ref_constante else ""
    print(f"[RESULTADO] {texto_cv}RMSE: {rmse:.3f} N | Erro médio: {erro_medio:.3f} N")
    print(f"[RESULTADO] Drive médio: {drive_medio:.2f} pps")
    print(f"[RESULTADO] MNs ativos: {len(mn_ativos)}/{len(mn_segment.spiketrains)} | Taxa média: {taxa_media:.2f} Hz")

    # 8. Figura
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    fig.suptitle(
        f"Feedback de força ({modo.replace('_', ' ')}): {condicao_nome} | Seed {seed}\n"
        f"Referência: {info_ref['descricao']}",
        fontsize=16,
        fontweight="bold",
    )
    axes[0].plot(time_s, forca_ref, "k--", linewidth=1.5, label="Alvo")
    axes[0].plot(time_s, forca_N, "C1", linewidth=1.5, label="Força simulada")
    axes[0].axvspan(inicio_janela, t_fim_onda, color="0.5", alpha=0.12, label="Janela de análise")
    axes[0].set_ylabel("Força (N)")
    axes[0].legend(loc="upper right")

    axes[1].plot(time_s, drive, "C0", linewidth=0.6, alpha=0.7, label="Comando descendente")
    if usar_ff:
        axes[1].plot(time_s, drive_ff, "k--", linewidth=1.2, label="Feedforward")
    axes[1].set_ylabel("Drive (pps)")
    axes[1].legend(loc="upper right")

    for i, st in enumerate(mn_segment.spiketrains):
        if len(st) > 0:
            axes[2].scatter(st.magnitude, np.full(len(st), i), s=0.8, c="C3")
    axes[2].set_ylabel("MN ID")
    axes[2].set_ylim(-1, len(mn_segment.spiketrains))

    axes[3].plot(time_s, erro_hist, "C2", linewidth=1.0)
    axes[3].axhline(0, color="k", linewidth=0.8)
    axes[3].set_ylabel(f"Erro (N)\n[atraso {atraso_fb_ms:.0f} ms]")
    axes[3].set_xlabel("Tempo (s)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, duracao_s)
    plt.tight_layout()

    arquivo_grafico = f"feedback_forca_{sufixo}.png"
    fig.savefig(save_path / arquivo_grafico, dpi=150)
    if mostrar_janela:
        plt.show()
    else:
        plt.close(fig)

    registrar_resumo_csv(
        save_path / "historico_feedback_forca.csv",
        {
            "data_hora": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "condicao": condicao_nome,
            "seed": seed,
            "modo": modo,
            "referencia": info_ref["descricao"],
            "forca_alvo_N": round(forca_pico_N, 3),
            "kp_pps_por_N": kp if malha_fechada else "",
            "ki_pps_por_N_s": ki if malha_fechada else "",
            "atraso_feedback_ms": atraso_fb_ms if malha_fechada else "",
            "feedforward_pps": nivel_ff if usar_ff else 0.0,
            "forca_media_plato_N": round(forca_media, 3),
            "cv_forca_plato_pct": round(cv_forca, 3) if ref_constante else "",
            "rmse_plato_N": round(rmse, 4),
            "erro_medio_plato_N": round(erro_medio, 4),
            "drive_medio_plato_pps": round(drive_medio, 3),
            "motoneuronios_ativos": len(mn_ativos),
            "taxa_media_mn_hz": round(taxa_media, 2),
            "arquivo_spikes": arquivo_spikes,
            "arquivo_series": arquivo_series,
            "arquivo_grafico": arquivo_grafico,
        },
    )
    print(f"[OK] Salvos em results/: {arquivo_spikes}, {arquivo_series}, {arquivo_grafico}")


def simular_feedback_forca(
    caminho_yaml: str,
    seed_arg: int | None = None,
    rodar_todas: bool = False,
    mostrar_janela: bool = True,
    forcar_malha_aberta: bool = False,
) -> None:
    parametros = carregar_parametros(caminho_yaml)
    load_nmodl_mechanisms()

    save_path = Path("./results")
    save_path.mkdir(exist_ok=True)

    config_sim = parametros.get("simulacao", {})
    seed_inicial = int(config_sim.get("seed_inicial", 1))
    if seed_arg is not None:
        seeds = [seed_arg]
    elif rodar_todas:
        seeds = [seed_inicial + i for i in range(int(config_sim.get("execucoes", 1)))]
    else:
        seeds = [seed_inicial]

    malha_fechada = bool(parametros.get("feedback_forca", {}).get("ativo", True))
    malha_fechada = malha_fechada and not forcar_malha_aberta

    for idx, seed in enumerate(seeds):
        executar_rodada_feedback(
            parametros,
            seed=seed,
            save_path=save_path,
            malha_fechada=malha_fechada,
            mostrar_janela=mostrar_janela and len(seeds) == 1,
        )
        if idx < len(seeds) - 1:
            gc.collect()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(
            "Uso: uv run python simular_feedback_forca.py <arquivo.yaml> "
            "[seed | --todas] [--sem-janela] [--malha-aberta]"
        )
        sys.exit(1)

    args_extras = sys.argv[2:]
    seed_arg = next((int(a) for a in args_extras if a.isdigit()), None)
    simular_feedback_forca(
        sys.argv[1],
        seed_arg=seed_arg,
        rodar_todas="--todas" in args_extras,
        mostrar_janela="--sem-janela" not in args_extras,
        forcar_malha_aberta="--malha-aberta" in args_extras,
    )
