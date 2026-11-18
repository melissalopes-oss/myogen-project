"""
Simulação do Comando Descendente e População de Motoneurônios (MyoGen).
Protocolo Realista: Contração Isométrica Trapezoidal (Favretto et al. 2023).
Suporte a execuções em lote (batch), sementes automáticas e registro em CSV.
"""

import sys
import csv
import itertools
from datetime import datetime
from pathlib import Path

import yaml
import joblib
import numpy as np
import quantities as pq
from matplotlib import pyplot as plt
from neo import AnalogSignal, Block, Segment, SpikeTrain
from neuron import h
from tqdm import tqdm

from myogen import get_random_generator, set_random_seed, simulator
from myogen.simulator.neuron import Network
from myogen.simulator.neuron.populations import AlphaMN__Pool, DescendingDrive__Pool
from myogen.utils.nmodl import load_nmodl_mechanisms
from myogen.utils.types import pps

plt.style.use("fivethirtyeight")


def gerar_perfil_drive(cfg_cmd: dict, timestep: pq.Quantity) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Gera o sinal do comando descendente com base no YAML.
    Suporta perfil trapezoidal (isométrico Favretto et al. 2023) ou senoidal.
    """
    tipo = cfg_cmd.get("tipo", "trapezoidal").lower()
    ruido_std = cfg_cmd.get("ruido_std", 1.0)

    if tipo == "trapezoidal":
        t_subida = cfg_cmd.get("tempo_subida_s", 1.0)
        t_plato = cfg_cmd.get("tempo_plato_s", 3.0)
        t_descida = cfg_cmd.get("tempo_descida_s", 1.0)
        duracao_total_s = t_subida + t_plato + t_descida

        dt_s = float(timestep.rescale(pq.s).magnitude)
        time_s = np.arange(0, duracao_total_s, dt_s)
        nivel_plato = cfg_cmd.get("nivel_platô_pps", cfg_cmd.get("nivel_plato_pps", 35.0))

        drive_raw = np.zeros_like(time_s)
        for i, t in enumerate(time_s):
            if t < t_subida:
                drive_raw[i] = (t / t_subida) * nivel_plato
            elif t < t_subida + t_plato:
                drive_raw[i] = nivel_plato
            elif t < duracao_total_s:
                t_rel = t - (t_subida + t_plato)
                drive_raw[i] = nivel_plato * (1.0 - (t_rel / t_descida))
            else:
                drive_raw[i] = 0.0

        # Adiciona variabilidade biológica estocástica
        ruido = get_random_generator().normal(0, ruido_std, size=len(time_s))
        drive_final = np.clip(drive_raw + ruido, 0, None)
        return time_s, drive_final, duracao_total_s

    else:
        # Modo senoidal clássico (fallback)
        freq_hz = cfg_cmd.get("frequencia_hz", 1.0)
        offset = cfg_cmd.get("offset_pps", 32.5)
        amplitude = cfg_cmd.get("amplitude_pps", 32.5)
        duracao_total_s = cfg_cmd.get("duracao_s", 5.0)

        dt_s = float(timestep.rescale(pq.s).magnitude)
        time_s = np.arange(0, duracao_total_s, dt_s)
        drive_raw = offset + amplitude * np.sin(2 * np.pi * freq_hz * time_s)
        ruido = get_random_generator().normal(0, ruido_std, size=len(time_s))
        drive_final = np.clip(drive_raw + ruido, 0, None)
        return time_s, drive_final, duracao_total_s


def population_psth(spiketrains, bin_size):
    """Calcula o PSTH populacional."""
    t_start = min(st.t_start for st in spiketrains).rescale(pq.s).magnitude
    t_stop = max(st.t_stop for st in spiketrains).rescale(pq.s).magnitude
    bs = (bin_size).rescale(pq.s).magnitude
    n_bins = int((t_stop - t_start) / bs)
    edges = t_start + np.arange(n_bins + 1) * bs
    spikes = np.concatenate([st.rescale(pq.s).magnitude for st in spiketrains])
    spikes = spikes[(spikes >= edges[0]) & (spikes < edges[-1])]
    counts, _ = np.histogram(spikes, bins=edges)
    return counts, edges[:-1]


def carregar_parametros(caminho_yaml: str) -> dict:
    """Lê os parâmetros do arquivo YAML."""
    with open(caminho_yaml, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def registrar_no_csv(caminho_csv: Path, dados: dict):
    """Salva os resultados da simulação em um arquivo CSV cumulativo."""
    arquivo_existe = caminho_csv.exists()
    colunas = [
        "data_hora",
        "condicao",
        "seed",
        "tipo_drive",
        "total_motoneuronios",
        "motoneuronios_ativos",
        "porcentagem_ativos",
        "taxa_media_mn_hz",
        "duracao_simulacao_s",
        "arquivo_spikes",
        "arquivo_grafico",
    ]
    with open(caminho_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=colunas)
        if not arquivo_existe:
            writer.writeheader()
        writer.writerow(dados)


def executar_uma_rodada(parametros: dict, seed: int, salvar_figuras: bool, save_path: Path):
    """Executa uma única simulação com uma semente específica."""
    condicao_nome = parametros["condicao"]
    cfg_cmd = parametros.get("comando_descendente", {})
    tipo_drive = cfg_cmd.get("tipo", "trapezoidal")

    print(f"\n{'='*60}")
    print(f"Rodando {condicao_nome} | Seed: {seed} | Drive: {tipo_drive}")
    print(f"{'='*60}")

    # Configura semente aleatória
    set_random_seed(seed)
    np.random.seed(seed)

    # 1. Configurando populações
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

    timestep = 0.1 * pq.ms
    h.secondorder = 2

    descending_drive_pool = DescendingDrive__Pool(
        n=parametros["numero_neuronios_corticoespinhais"],
        process_type="poisson",
        timestep__ms=timestep,
        poisson_batch_size=parametros["numero_neuronios_corticoespinhais"],
    )

    # 2. Comando Descendente Realista (Trapezoidal ou Senoidal)
    time_s, drive_vals, duracao_total_s = gerar_perfil_drive(cfg_cmd, timestep)
    simulation_time = duracao_total_s * 1000.0 * pq.ms

    drive_signal = AnalogSignal(
        signal=drive_vals * pps, sampling_period=timestep.rescale(pq.s)
    )

    # Conexões de Rede
    network = Network({"DD": descending_drive_pool, "aMN": motor_neuron_pool})
    network.connect(source="DD", target="aMN", probability=0.5, weight__uS=0.15 * pq.uS)
    network.connect_from_external(source="cortical_input", target="DD", weight__uS=1.0 * pq.uS)
    dd_netcons = network.get_netcons("cortical_input", "DD")

    # Gravadores de Disparo
    dd_spike_times = [[] for _ in range(len(descending_drive_pool))]
    mn_spike_recorders = []

    for cell in motor_neuron_pool:
        spike_recorder = h.Vector()
        nc = h.NetCon(cell.soma(0.5)._ref_v, None, sec=cell.soma)
        nc.threshold = 50
        nc.record(spike_recorder)
        mn_spike_recorders.append(spike_recorder)

    # 3. Execução temporal no NEURON
    h.load_file("stdrun.hoc")
    h.dt = float(timestep.rescale(pq.ms).magnitude)
    h.tstop = float(simulation_time.rescale(pq.ms).magnitude)

    for section, voltage in itertools.chain.from_iterable(
        zip(*pool.get_initialization_data()) for pool in [motor_neuron_pool, descending_drive_pool]
    ):
        section.v = voltage

    h.finitialize()
    step_counter = 0

    with tqdm(
        total=float(simulation_time),
        desc=f"Running {condicao_nome} (seed {seed})",
        unit="ms",
        bar_format="{l_bar}{bar}| {n:.2f}/{total:.2f} ms [{elapsed}<{remaining}, {rate_fmt}]",
    ) as pbar:
        while h.t < h.tstop:
            current_drive_qty = drive_signal[min(step_counter, len(drive_signal) - 1)]
            current_drive_val = float(current_drive_qty.magnitude)

            for dd_cell in descending_drive_pool:
                if dd_cell.integrate(current_drive_val):
                    dd_spike_times[dd_cell.pool__ID].append(h.t)
                    spike_time = h.t + 1
                    if spike_time < h.tstop:
                        dd_netcons[dd_cell.pool__ID].event(spike_time)

            h.fadvance()
            step_counter += 1
            pbar.update(float(timestep))

    # 4. Empacotamento em Neo
    spike_train_block = Block(name=f"Drive Spike Trains - {condicao_nome} - Seed {seed}")
    dd_segment = Segment(name="Descending Drive")
    dd_segment.spiketrains = [
        SpikeTrain(
            (np.array(spike_times) * pq.ms).rescale(pq.s),
            t_stop=simulation_time.rescale(pq.s),
            sampling_rate=(1 / (h.dt * pq.ms)).rescale(pq.Hz),
            sampling_period=h.dt * pq.ms,
            name=f"DD_{i}",
        )
        for i, spike_times in enumerate(dd_spike_times)
    ]

    mn_segment = Segment(name="Motor Neurons")
    mn_segment.spiketrains = [
        SpikeTrain(
            (np.array(recorder.as_numpy()) * pq.ms).rescale(pq.s),
            t_stop=simulation_time.rescale(pq.s),
            sampling_rate=(1 / (h.dt * pq.ms)).rescale(pq.Hz),
            sampling_period=h.dt * pq.ms,
            name=f"MN_{i}",
        )
        for i, recorder in enumerate(mn_spike_recorders)
    ]
    spike_train_block.segments.append(mn_segment)

    # Salva arquivos de disparos
    arquivo_spikes_seed = f"spike_trains_{condicao_nome.lower()}_seed{seed}.pkl"
    joblib.dump(spike_train_block, save_path / arquivo_spikes_seed)

    # Arquivo padrão para alimentar o HD-sEMG
    arquivo_spikes_padrao = f"sine_dd_spike_trains_{condicao_nome.lower()}.pkl"
    joblib.dump(spike_train_block, save_path / arquivo_spikes_padrao)

    # 5. Cálculo de Métricas
    total_mn = motor_neuron_pool.n
    mn_com_disparo = [st for st in mn_segment.spiketrains if len(st) > 0]
    active_mn_count = len(mn_com_disparo)
    porcentagem_ativos = (active_mn_count / total_mn) * 100.0

    taxas = [len(st) / duracao_total_s for st in mn_com_disparo]
    taxa_media_hz = float(np.mean(taxas)) if len(taxas) > 0 else 0.0

    print(f"\n[RESULTADO] Motoneurônios ativos: {active_mn_count}/{total_mn} ({porcentagem_ativos:.1f}%)")
    print(f"[RESULTADO] Taxa média de disparo (neurônios ativos): {taxa_media_hz:.2f} Hz")

    # 6. Geração e Salvamento da Figura
    fig, axes = plt.subplots(4, 1, figsize=(15, 12), sharex=True)
    titulo_tipo = "Isométrico Trapezoidal (30% CVM)" if tipo_drive == "trapezoidal" else "Senoidal"
    fig.suptitle(
        f"Simulação Artigo: {condicao_nome} | {titulo_tipo} | Seed {seed}",
        fontsize=16,
        fontweight="bold",
    )

    axes[0].plot(time_s, drive_vals, "b-", linewidth=2, label="Drive Cortical (pps)")
    axes[0].set_ylabel("Drive (pps)")
    axes[0].set_title(f"Perfil de Comando Descendente ({tipo_drive.capitalize()})")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    dd_colors = plt.get_cmap("Blues")(np.linspace(0.3, 0.8, len(dd_segment.spiketrains)))
    for i, (spiketrain, color) in enumerate(zip(dd_segment.spiketrains, dd_colors)):
        if len(spiketrain) > 0:
            axes[1].scatter(spiketrain.magnitude, [i] * len(spiketrain), c=[color], s=0.8, alpha=0.8)

    axes[1].set_ylabel("DD Neuron ID")
    axes[1].set_title(f"Descending Drive Population Activity (n={descending_drive_pool.n})")
    axes[1].set_ylim(-1, descending_drive_pool.n)
    axes[1].grid(True, alpha=0.3)

    mn_colors = plt.get_cmap("Reds")(np.linspace(0.3, 0.9, len(mn_segment.spiketrains)))
    for i, (spiketrain, color) in enumerate(zip(mn_segment.spiketrains, mn_colors)):
        if len(spiketrain) > 0:
            spike_times = spiketrain.rescale(pq.s).magnitude
            axes[2].scatter(spike_times, [i] * len(spike_times), c=[color], s=1.0, alpha=0.8)

    axes[2].set_ylabel("Motor Neuron ID\n(Recruitment Order)")
    axes[2].set_title(
        f"Motor Neuron Population Activity (n={active_mn_count}/{total_mn} active)"
    )
    axes[2].set_ylim(-1, total_mn)
    axes[2].grid(True, alpha=0.3)

    bin_size_ms = 100
    dd_counts, bin_centers_s = population_psth(dd_segment.spiketrains, bin_size_ms * pq.ms)
    dd_rates_binned = dd_counts / (bin_size_ms / 1000.0) / descending_drive_pool.n

    mn_counts, _ = population_psth(mn_segment.spiketrains, bin_size_ms * pq.ms)
    mn_rates_binned = mn_counts / (bin_size_ms / 1000.0) / total_mn

    axes[3].plot(bin_centers_s, dd_rates_binned, "b-", linewidth=2, label="DD Population", alpha=0.8)
    axes[3].plot(bin_centers_s, mn_rates_binned, "r-", linewidth=2, label="MN Population", alpha=0.8)
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylabel("Population Rate (Hz)")
    axes[3].set_title("Taxa de Disparo da População ao Longo do Tempo")
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)

    for ax in axes:
        ax.set_xlim(0, duracao_total_s)

    plt.tight_layout()

    arquivo_grafico = f"grafico_{condicao_nome.lower()}_seed{seed}.png"
    if salvar_figuras:
        fig.savefig(save_path / arquivo_grafico, dpi=150)
        print(f"[OK] Gráfico salvo em: results/{arquivo_grafico}")

    num_total_execucoes = parametros.get("simulacao", {}).get("execucoes", 1)
    if num_total_execucoes == 1:
        plt.show()
    else:
        plt.close(fig)

    # 7. Registra no CSV
    caminho_csv = save_path / "historico_simulacoes.csv"
    registro = {
        "data_hora": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "condicao": condicao_nome,
        "seed": seed,
        "tipo_drive": tipo_drive,
        "total_motoneuronios": total_mn,
        "motoneuronios_ativos": active_mn_count,
        "porcentagem_ativos": round(porcentagem_ativos, 2),
        "taxa_media_mn_hz": round(taxa_media_hz, 2),
        "duracao_simulacao_s": duracao_total_s,
        "arquivo_spikes": arquivo_spikes_seed,
        "arquivo_grafico": arquivo_grafico,
    }
    registrar_no_csv(caminho_csv, registro)
    print(f"[OK] Dados registrados em: {caminho_csv.name}")


def rodar_simulacao(caminho_yaml: str):
    """Lê o YAML e executa a bateria de simulações."""
    parametros = carregar_parametros(caminho_yaml)
    load_nmodl_mechanisms()

    save_path = Path("./results")
    save_path.mkdir(exist_ok=True)

    config_sim = parametros.get("simulacao", {})
    num_execucoes = config_sim.get("execucoes", 1)
    seed_inicial = config_sim.get("seed_inicial", 1)
    salvar_figuras = config_sim.get("salvar_figuras", True)

    print(f"\n{'#'*60}")
    print(f"BATERIA DE SIMULAÇÕES: {parametros['condicao']}")
    print(f"Total de repetições: {num_execucoes} (Seeds: {seed_inicial} até {seed_inicial + num_execucoes - 1})")
    print(f"{'#'*60}")

    for i in range(num_execucoes):
        seed_atual = seed_inicial + i
        executar_uma_rodada(parametros, seed=seed_atual, salvar_figuras=salvar_figuras, save_path=save_path)

    print(f"\n{'='*60}")
    print(f"Bateria finalizada com sucesso!")
    print(f"Confira a tabela de resultados em: results/historico_simulacoes.csv")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso correto: uv run python simular_artigo.py <arquivo.yaml>")
        print("Exemplo: uv run python simular_artigo.py settings/parametros_normal.yaml")
        sys.exit(1)

    caminho = sys.argv[1]
    rodar_simulacao(caminho)

#uv run python exemplos/meus_exemplos/simular_artigo.py settings/parametros_dpn.yaml
#uv run python exemplos/meus_exemplos/simular_artigo.py settings/parametros_normal.yaml