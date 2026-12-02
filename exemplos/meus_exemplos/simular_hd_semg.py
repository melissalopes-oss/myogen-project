"""
Simulação de HD-sEMG (High-Density Surface EMG) a partir dos parâmetros do artigo.
Configurações anatômicas e de eletrodos carregadas dinamicamente do YAML.
Matriz 8x4 (32 canais), IED 8 mm, Tibial Anterior (Favretto et al. 2023).
Salva os sinais de EMG gerados em CSV (canal a canal) e um resumo em historico_hdsemg.csv.
"""

import csv
import gc
import sys
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import quantities as pq
import yaml

from myogen import set_random_seed, simulator
from myogen.utils.neo import signal_to_grid

plt.style.use("fivethirtyeight")


def carregar_parametros(caminho_yaml: str) -> dict:
    """Carrega o arquivo YAML com os parâmetros da simulação."""
    with open(caminho_yaml, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def salvar_emg_para_csv(
    emg_grid_uV: np.ndarray, time_s: np.ndarray, caminho_csv: Path
) -> None:
    """Exporta todos os canais da grade HD-sEMG (em uV) para um arquivo CSV."""
    _, n_linhas, n_colunas = emg_grid_uV.shape
    dados = {"tempo_s": time_s}
    for r in range(n_linhas):
        for c in range(n_colunas):
            dados[f"E_{r}_{c}_uV"] = emg_grid_uV[:, r, c]

    df = pd.DataFrame(dados)
    df.to_csv(caminho_csv, index=False, float_format="%.4f")


def registrar_resumo_emg_csv(caminho_csv: Path, dados: dict) -> None:
    """Registra métricas resumo do HD-sEMG gerado em um CSV cumulativo."""
    arquivo_existe = caminho_csv.exists()
    colunas = [
        "data_hora",
        "condicao",
        "seed",
        "grade_eletrodos",
        "total_canais",
        "freq_amostragem_hz",
        "duracao_s",
        "mus_simuladas",
        "total_fibras",
        "rms_medio_uV",
        "pico_a_pico_medio_uV",
        "arquivo_csv_sinais",
        "arquivo_grafico",
    ]
    with open(caminho_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=colunas)
        if not arquivo_existe:
            writer.writeheader()
        writer.writerow(dados)


def obter_ou_criar_modelo_muscular(
    parametros: dict,
    recruitment_thresholds: np.ndarray,
    condicao_nome: str,
    seed: int,
    save_path: Path,
) -> simulator.Muscle:
    """Carrega cache anatômico do músculo se os parâmetros e seed forem idênticos; caso contrário cria."""
    cfg_musculo = parametros.get("musculo", {})
    raio_m = float(cfg_musculo.get("raio_musculo_mm", 4.9))
    densidade_f = float(cfg_musculo.get("densidade_fibras_mm2", 400.0))
    raio_o = float(cfg_musculo.get("raio_osso_mm", 1.0))
    gordura = float(cfg_musculo.get("espessura_gordura_mm", 5.7))

    assinatura_atual = (
        condicao_nome,
        seed,
        int(parametros["numero_motoneuronios"]),
        float(parametros["forca_minima_N"]),
        float(parametros["forca_maxima_N"]),
        raio_m,
        densidade_f,
        raio_o,
        gordura,
    )
    arquivo_cache = save_path / f"cache_muscle_{condicao_nome.lower()}_seed{seed}.pkl"

    if arquivo_cache.exists():
        cache = joblib.load(arquivo_cache)
        if isinstance(cache, dict) and cache.get("assinatura") == assinatura_atual:
            print(f"   [CACHE] Reaproveitando modelo muscular salvo: {arquivo_cache.name}")
            return cache["muscle"]

    muscle = simulator.Muscle(
        recruitment_thresholds=recruitment_thresholds,
        radius_bone__mm=raio_o * pq.mm,
        fiber_density__fibers_per_mm2=densidade_f * (pq.mm**-2),
        fat_thickness__mm=gordura * pq.mm,
        radius__mm=raio_m * pq.mm,
        autorun=True,
    )
    joblib.dump({"assinatura": assinatura_atual, "muscle": muscle}, arquivo_cache)
    return muscle


def carregar_spike_trains(condicao_nome: str, seed: int, save_path: Path):
    """Busca o arquivo de spike trains específico da seed ou o arquivo padrão."""
    arquivo_seed = save_path / f"spike_trains_{condicao_nome.lower()}_seed{seed}.pkl"
    if arquivo_seed.exists():
        return joblib.load(arquivo_seed), arquivo_seed

    arquivo_padrao = save_path / f"sine_dd_spike_trains_{condicao_nome.lower()}.pkl"
    if arquivo_padrao.exists():
        return joblib.load(arquivo_padrao), arquivo_padrao

    return None, arquivo_seed


def executar_hd_semg_rodada(
    parametros: dict,
    seed: int,
    save_path: Path,
    mostrar_janela: bool = True,
) -> None:
    """Executa a geração de HD-sEMG para uma condição e seed, salvando CSV e PNG."""
    condicao_nome = parametros["condicao"]
    print(f"\n{'=' * 60}")
    print(f"Simulando HD-sEMG | Condição: {condicao_nome} | Seed: {seed}")
    print(f"{'=' * 60}\n")

    set_random_seed(seed)
    np.random.seed(seed)

    # 1. Limiares de recrutamento e disparos neurais
    razao_recrutamento = parametros["forca_maxima_N"] / parametros["forca_minima_N"]
    recruitment_thresholds, _ = simulator.RecruitmentThresholds(
        N=parametros["numero_motoneuronios"],
        recruitment_range__ratio=razao_recrutamento,
        mode="combined",
        deluca__slope=5,
    )

    spike_train_block, arquivo_spikes = carregar_spike_trains(condicao_nome, seed, save_path)
    if spike_train_block is None:
        print(f"[AVISO] Arquivo {arquivo_spikes.name} não encontrado.")
        print("Certifique-se de ter rodado o simular_artigo.py antes para gerar os disparos!")
        return
    print(f"[OK] Carregando spike trains de: {arquivo_spikes.name}")

    # 2. Modelo muscular (Tibial Anterior - Parâmetros do YAML)
    print("\n2. Criando/carregando modelo anatômico do músculo (Tibial Anterior)...")
    muscle = obter_ou_criar_modelo_muscular(
        parametros, recruitment_thresholds, condicao_nome, seed, save_path
    )
    total_fibras = int(sum(muscle.resulting_number_of_innervated_fibers))
    print(f"   Total de fibras musculares geradas: {total_fibras}")
    print(f"   Espessura de gordura simulada: {muscle.fat_thickness__mm}")

    # 3. Grade de Eletrodos HD-sEMG (OT Bioelettronica - Favretto 2023)
    print("\n3. Configurando a Grade de Eletrodos (HD-sEMG Array)...")
    cfg_eletrodos = parametros.get("eletrodos", {})
    n_linhas = int(cfg_eletrodos.get("linhas", 8))
    n_colunas = int(cfg_eletrodos.get("colunas", 4))
    ied = cfg_eletrodos.get("distancia_intereletrodo_mm", 8.0) * pq.mm
    raio_e = cfg_eletrodos.get("raio_eletrodo_mm", 1.0) * pq.mm
    modo_diff = cfg_eletrodos.get("modo_diferenciacao", "monopolar")
    freq_amostragem = cfg_eletrodos.get("frequencia_amostragem_hz", 2000.0) * pq.Hz

    print(f"   Geometria: Matriz {n_linhas}x{n_colunas} ({n_linhas * n_colunas} canais) | IED: {ied}")

    electrode_grid = simulator.SurfaceElectrodeArray(
        num_rows=n_linhas,
        num_cols=n_colunas,
        inter_electrode_distances__mm=ied,
        electrode_radius__mm=raio_e,
        differentiation_mode=modo_diff,
        bending_radius__mm=muscle.radius__mm + muscle.skin_thickness__mm + muscle.fat_thickness__mm,
    )

    mus_simuladas = min(20, int(parametros["numero_motoneuronios"]))
    surface_emg = simulator.SurfaceEMG(
        muscle_model=muscle,
        electrode_arrays=[electrode_grid],
        sampling_frequency__Hz=freq_amostragem,
        sampling_points_in_t_and_z_domains=256,
        sampling_points_in_theta_domain=16,
        MUs_to_simulate=list(range(mus_simuladas)),
    )

    print("   Simulando os potenciais de ação na superfície (MUAPs)...")
    surface_emg.simulate_muaps()

    # 4. Convolução dos MUAPs com os Spike Trains -> Geração do EMG
    print("\n4. Gerando sinais de HD-sEMG (convolução + ruído)...")
    surface_emg.simulate_surface_emg(spike_train__Block=spike_train_block)
    noisy_emg_block = surface_emg.add_noise(snr__dB=15.0)

    signal_segment = noisy_emg_block.groups[0].segments[0].analogsignals[0]
    emg_grid_uV = signal_to_grid(signal_segment) * 1000.0  # mV -> uV
    freq_hz = float(freq_amostragem.magnitude)
    time_s = np.arange(emg_grid_uV.shape[0]) / freq_hz
    duracao_s = float(emg_grid_uV.shape[0] / freq_hz)

    # 5. Exportação para CSV (Sinais completos + Resumo)
    print("\n5. Salvando sinais de HD-sEMG em CSV...")
    nome_csv_sinais = f"hdsemg_sinais_{condicao_nome.lower()}_seed{seed}_{n_linhas}x{n_colunas}.csv"
    caminho_csv_sinais = save_path / nome_csv_sinais
    salvar_emg_para_csv(emg_grid_uV, time_s, caminho_csv_sinais)
    print(f"[OK] Sinais completos salvos em: results/{nome_csv_sinais}")

    rms_por_canal = np.sqrt(np.mean(emg_grid_uV**2, axis=0))
    pico_a_pico_por_canal = np.ptp(emg_grid_uV, axis=0)
    rms_medio_uV = float(np.mean(rms_por_canal))
    pico_a_pico_medio_uV = float(np.mean(pico_a_pico_por_canal))

    # 6. Visualização da Grade de Eletrodos
    print("\n6. Gerando os gráficos dos canais de HD-sEMG...")
    fig, axes = plt.subplots(
        n_linhas, n_colunas, figsize=(14, 12), sharex=True, sharey=False, squeeze=False
    )
    fig.suptitle(
        f"Sinais HD-sEMG (Grade {n_linhas}x{n_colunas} - Tibial Anterior) - {condicao_nome} | Seed {seed}",
        fontsize=16,
        fontweight="bold",
    )

    for r in range(n_linhas):
        for c in range(n_colunas):
            ax = axes[r, c]
            ax.plot(time_s, emg_grid_uV[:, r, c], color="C0", linewidth=0.8)
            ax.set_title(f"[{r},{c}]", fontsize=8)
            ax.grid(True, alpha=0.2)

    for ax in axes[-1, :]:
        ax.set_xlabel("Tempo (s)", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("Amplitude (uV)", fontsize=8)

    plt.tight_layout()

    nome_grafico = f"hdsemg_{condicao_nome.lower()}_seed{seed}_{n_linhas}x{n_colunas}.png"
    fig.savefig(save_path / nome_grafico, dpi=150)
    print(f"[OK] Gráfico de HD-sEMG salvo em: results/{nome_grafico}")

    caminho_resumo_csv = save_path / "historico_hdsemg.csv"
    registrar_resumo_emg_csv(
        caminho_resumo_csv,
        {
            "data_hora": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "condicao": condicao_nome,
            "seed": seed,
            "grade_eletrodos": f"{n_linhas}x{n_colunas}",
            "total_canais": n_linhas * n_colunas,
            "freq_amostragem_hz": freq_hz,
            "duracao_s": round(duracao_s, 2),
            "mus_simuladas": mus_simuladas,
            "total_fibras": total_fibras,
            "rms_medio_uV": round(rms_medio_uV, 2),
            "pico_a_pico_medio_uV": round(pico_a_pico_medio_uV, 2),
            "arquivo_csv_sinais": nome_csv_sinais,
            "arquivo_grafico": nome_grafico,
        },
    )
    print(f"[OK] Resumo registrado em: results/{caminho_resumo_csv.name}")

    if mostrar_janela:
        plt.show()
    else:
        plt.close(fig)

    print(f"\n[SUCESSO] HD-sEMG para {condicao_nome} (Seed {seed}) concluído!")


def simular_hd_semg(
    caminho_yaml: str,
    seed_arg: int | None = None,
    rodar_todas: bool = False,
    mostrar_janela: bool = True,
) -> None:
    """Controla a execução única ou em lote do HD-sEMG a partir do YAML."""
    parametros = carregar_parametros(caminho_yaml)
    save_path = Path("./results")
    save_path.mkdir(exist_ok=True)

    config_sim = parametros.get("simulacao", {})
    seed_inicial = int(config_sim.get("seed_inicial", 1))

    if seed_arg is not None:
        seeds = [seed_arg]
    elif rodar_todas:
        num_execucoes = int(config_sim.get("execucoes", 1))
        seeds = [seed_inicial + i for i in range(num_execucoes)]
    else:
        seeds = [seed_inicial]

    for idx, seed in enumerate(seeds):
        executar_hd_semg_rodada(
            parametros,
            seed=seed,
            save_path=save_path,
            mostrar_janela=mostrar_janela and len(seeds) == 1,
        )
        if idx < len(seeds) - 1:
            gc.collect()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: uv run python simular_hd_semg.py <arquivo.yaml> [seed | --todas] [--sem-janela]")
        print("Exemplo: uv run python exemplos/meus_exemplos/simular_hd_semg.py settings/parametros_dpn.yaml 1")
        sys.exit(1)

    caminho = sys.argv[1]
    args_extras = sys.argv[2:]
    rodar_todas = "--todas" in args_extras
    mostrar_janela = "--sem-janela" not in args_extras
    seed_arg = None
    for arg in args_extras:
        if arg.isdigit():
            seed_arg = int(arg)
            break

    simular_hd_semg(
        caminho,
        seed_arg=seed_arg,
        rodar_todas=rodar_todas,
        mostrar_janela=mostrar_janela,
    )
