"""
Simulação de HD-sEMG (High-Density Surface EMG) a partir dos parâmetros do artigo.
Configurações anatômicas e de eletrodos carregadas dinamicamente do YAML.
Matriz 8x4 (32 canais), IED 8 mm, Tibial Anterior (Favretto et al. 2023).
"""

import sys
from pathlib import Path
import yaml
import joblib
import numpy as np
import quantities as pq
import matplotlib.pyplot as plt

from myogen import simulator
from myogen.utils.neo import signal_to_grid

plt.style.use("fivethirtyeight")


def carregar_parametros(caminho_yaml: str) -> dict:
    """Carrega o arquivo YAML com os parâmetros da simulação."""
    with open(caminho_yaml, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def simular_hd_semg(caminho_yaml: str):
    # 1. Carrega parâmetros do YAML
    parametros = carregar_parametros(caminho_yaml)
    condicao_nome = parametros["condicao"]

    print(f"\n{'=' * 60}")
    print(f"Simulando HD-sEMG para a Condição: {condicao_nome}")
    print(f"{'=' * 60}\n")

    save_path = Path("./results")
    save_path.mkdir(exist_ok=True)

    # Limiares de recrutamento
    razao_recrutamento = parametros["forca_maxima_N"] / parametros["forca_minima_N"]
    recruitment_thresholds, _ = simulator.RecruitmentThresholds(
        N=parametros["numero_motoneuronios"],
        recruitment_range__ratio=razao_recrutamento,
        mode="combined",
        deluca__slope=5,
    )

    # Carrega spike trains gerados pelo simular_artigo.py
    arquivo_spikes = save_path / f"sine_dd_spike_trains_{condicao_nome.lower()}.pkl"
    if arquivo_spikes.exists():
        print(f"[OK] Carregando spike trains salvos de: {arquivo_spikes.name}")
        spike_train_block = joblib.load(arquivo_spikes)
    else:
        print(f"[AVISO] Arquivo {arquivo_spikes.name} não encontrado.")
        print("Certifique-se de ter rodado o simular_artigo.py antes para gerar os disparos!")
        return

    # 2. Modelo muscular (Tibial Anterior - Parâmetros do YAML)
    print("\n2. Criando o modelo anatômico do músculo (Muscle - Tibial Anterior)...")
    cfg_musculo = parametros.get("musculo", {})
    raio_m = cfg_musculo.get("raio_musculo_mm", 4.9) * pq.mm
    densidade_f = cfg_musculo.get("densidade_fibras_mm2", 400.0) * (pq.mm**-2)
    raio_o = cfg_musculo.get("raio_osso_mm", 1.0) * pq.mm
    gordura = cfg_musculo.get("espessura_gordura_mm", 5.7) * pq.mm

    muscle = simulator.Muscle(
        recruitment_thresholds=recruitment_thresholds,
        radius_bone__mm=raio_o,
        fiber_density__fibers_per_mm2=densidade_f,
        fat_thickness__mm=gordura,
        radius__mm=raio_m,
        autorun=True,
    )
    print(f"   Total de fibras musculares geradas: {sum(muscle.resulting_number_of_innervated_fibers)}")
    print(f"   Espessura de gordura simulada: {gordura}")

    # 3. Grade de Eletrodos HD-sEMG
    print("\n3. Configurando a Grade de Eletrodos (HD-sEMG Array)...")
    cfg_eletrodos = parametros.get("eletrodos", {})
    n_linhas = cfg_eletrodos.get("linhas", 8)
    n_colunas = cfg_eletrodos.get("colunas", 4)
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

    surface_emg = simulator.SurfaceEMG(
        muscle_model=muscle,
        electrode_arrays=[electrode_grid],
        sampling_frequency__Hz=freq_amostragem,
        sampling_points_in_t_and_z_domains=256,
        sampling_points_in_theta_domain=16,
        MUs_to_simulate=list(range(min(20, parametros["numero_motoneuronios"]))),
    )

    print("   Simulando os potenciais de ação na superfície (MUAPs)...")
    surface_emg.simulate_muaps()

    # 4. Convolução dos MUAPs com os Spike Trains
    print("\n4. Convolvendo os MUAPs com os Spike Trains...")
    surface_emg_signals = surface_emg.simulate_surface_emg(spike_train__Block=spike_train_block)
    noisy_emg_block = surface_emg.add_noise(snr__dB=15.0)

    # 5. Visualização da Grade de Eletrodos (8x4)
    print("\n5. Gerando os gráficos dos canais de HD-sEMG...")
    signal_segment = noisy_emg_block.groups[0].segments[0].analogsignals[0]
    emg_grid_3d = signal_to_grid(signal_segment)

    time_s = np.arange(emg_grid_3d.shape[0]) / float(freq_amostragem.magnitude)

    fig, axes = plt.subplots(n_linhas, n_colunas, figsize=(14, 12), sharex=True, sharey=False)
    fig.suptitle(
        f"Sinais HD-sEMG (Grade {n_linhas}x{n_colunas} - Tibial Anterior) - {condicao_nome}",
        fontsize=16,
        fontweight="bold",
    )

    for r in range(n_linhas):
        for c in range(n_colunas):
            canal_uV = emg_grid_3d[:, r, c] * 1000.0  # mV -> uV
            ax = axes[r, c] if n_linhas > 1 and n_colunas > 1 else axes[max(r, c)]
            ax.plot(time_s, canal_uV, color="C0", linewidth=0.8)
            ax.set_title(f"[{r},{c}]", fontsize=8)
            ax.grid(True, alpha=0.2)

    # Ajusta rótulos dos eixos externos
    if n_linhas > 1 and n_colunas > 1:
        for ax in axes[-1, :]:
            ax.set_xlabel("Tempo (s)", fontsize=9)
        for ax in axes[:, 0]:
            ax.set_ylabel("Amplitude (uV)", fontsize=8)

    plt.tight_layout()

    # Salva o gráfico do HD-sEMG automaticamente
    arquivo_fig_emg = save_path / f"hdsemg_{condicao_nome.lower()}_{n_linhas}x{n_colunas}.png"
    plt.savefig(arquivo_fig_emg, dpi=150)
    print(f"[OK] Gráfico de HD-sEMG salvo em: results/{arquivo_fig_emg.name}")

    plt.show()
    print(f"\n[SUCESSO] Simulação de HD-sEMG para {condicao_nome} concluída com sucesso!")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: uv run python simular_hd_semg.py <arquivo.yaml>")
        print("Exemplo: uv run python simular_hd_semg.py settings/parametros_normal.yaml")
        sys.exit(1)

    caminho = sys.argv[1]
    simular_hd_semg(caminho)
