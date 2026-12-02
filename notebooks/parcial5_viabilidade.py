# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Detecção de música gerada por IA com aprendizado de uma classe
# ## Parcial 5 — Resultados preliminares e análise de viabilidade
#
# **Autora:** Juliana Carvalho de Souza — UTFPR Campo Mourão
# **Disciplina:** Metodologia de Pesquisa em Computação
#
# Este notebook verifica se a proposta é executável com recursos públicos:
#
# 1. **Dados** — baixa uma amostra de músicas reais (FMA) e de músicas geradas por IA
#    (SONICS), separadas por versão do gerador, sem baixar as bases inteiras.
# 2. **Análise exploratória** — durações, taxas de amostragem, banda de frequência e espectrogramas.
# 3. **Representações** — MFCC (estatísticas) e *embeddings* PANNs CNN14.
# 4. **Primeiro experimento** — OC-SVM treinada **apenas com músicas reais** *vs.*
#    classificador binário treinado com um gerador e testado nos outros.
# 5. **Métricas** — AUC-ROC, EER, TPR@5%FPR e teste de DeLong.
#
# **Experimentos** (escolha com `EXPERIMENTO` na célula de configuração):
#
# | `EXPERIMENTO` | Músicas reais | Filtro | Objetivo |
# |---|---|---|---|
# | 1 | 8 gêneros do FMA | nenhum | Experimento original |
# | 2 | 8 gêneros do FMA | passa-baixa 6 kHz | Controle de viés de **banda** |
# | 3 | Pop, Rock, Hip-Hop, Folk, International | passa-baixa 6 kHz | Controle de viés de **conteúdo** (estilo musical) |
#
# > **Como executar:** `Ambiente de execução → Alterar o tipo de ambiente → GPU (T4)` e depois
# > `Executar tudo`. Tempo estimado: 40–90 min (a maior parte é download). No final, um arquivo
# > `resultados_<experimento>.zip` é baixado com tabelas e figuras.
#
# Nenhum áudio é salvo no repositório: o SONICS tem licença CC BY-NC 4.0 e o FMA tem licenças
# individuais por faixa. O notebook baixa tudo direto das fontes oficiais.

# %% [markdown]
# ## 0. Configuração

# %%
import os, sys, json, time, random, subprocess, zipfile, shutil, warnings
from pathlib import Path

warnings.filterwarnings("ignore")

IN_COLAB = "google.colab" in sys.modules
# TEST_MODE=True gera áudio sintético e não baixa nada (usado só para testar o código).
TEST_MODE = os.environ.get("PARCIAL5_TEST", "0") == "1"

# ---- parâmetros do experimento ----
N_REAL_TRACKS   = 1500    # faixas do fma_small (30 s cada)
N_FAKE_PER_ALGO = 200     # músicas por versão de gerador do SONICS
SR              = 16000   # SONICS foi processado a 16 kHz; padronizamos tudo nessa taxa
SEG_SECONDS     = 10      # duração de cada trecho
SEGS_PER_TRACK  = 3       # trechos por música
FPR_TARGET      = 0.05    # FPR do ponto de operação (TPR@5%FPR)
OCSVM_NU        = 0.05
SEED            = 42

# ---- qual experimento rodar (1, 2 ou 3) ----
EXPERIMENTO     = 3

GENEROS_SONICS = ["Pop", "Rock", "Hip-Hop", "Folk", "International"]
CONFIG_EXP = {
    # nome da pasta de resultados        filtro passa-baixa   gêneros das músicas reais
    1: dict(nome="exp1_original",                  LOWPASS_HZ=None, GENEROS_REAIS=None),
    2: dict(nome="exp2_passa_baixa_6khz",          LOWPASS_HZ=6000, GENEROS_REAIS=None),
    3: dict(nome="exp3_generos_passa_baixa_6khz",  LOWPASS_HZ=6000, GENEROS_REAIS=GENEROS_SONICS),
}
EXP_NOME      = CONFIG_EXP[EXPERIMENTO]["nome"]
LOWPASS_HZ    = CONFIG_EXP[EXPERIMENTO]["LOWPASS_HZ"]     # filtro aplicado a TODAS as músicas
GENEROS_REAIS = CONFIG_EXP[EXPERIMENTO]["GENEROS_REAIS"]  # None = todos os gêneros do fma_small
print(f"Experimento {EXPERIMENTO}: {EXP_NOME} | filtro: {LOWPASS_HZ} Hz | gêneros: {GENEROS_REAIS or 'todos'}")

if TEST_MODE:
    N_REAL_TRACKS, N_FAKE_PER_ALGO = 120, 30

DATA = Path("data");    DATA.mkdir(exist_ok=True)
OUT  = Path("results") / EXP_NOME; OUT.mkdir(parents=True, exist_ok=True)
FIG  = OUT / "figures"; FIG.mkdir(exist_ok=True)

random.seed(SEED)
TIMINGS = {}

def tic(name):
    TIMINGS[name] = time.time()

def toc(name):
    TIMINGS[name] = round(time.time() - TIMINGS[name], 1)
    print(f"[tempo] {name}: {TIMINGS[name]} s")

# %%
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "remotezip", "panns-inference", "huggingface_hub"], check=True)

import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.decomposition import PCA
from scipy import stats
from scipy.signal import butter, sosfiltfilt

np.random.seed(SEED)
print("librosa", librosa.__version__)

try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"
print("Dispositivo:", DEVICE)

# %% [markdown]
# ## 1. Funções de download seletivo
#
# As duas bases são distribuídas em arquivos ZIP grandes (`fma_small.zip` tem ~7 GB; o SONICS
# tem 32,6 GB). Com `remotezip`, lemos apenas o índice do ZIP e baixamos só os arquivos
# escolhidos, por requisições HTTP com *range*. Se o servidor não aceitar, cai no download completo.

# %%
def extract_members(url, members, dest):
    """Extrai `members` de um ZIP (remoto ou local) para `dest`."""
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    todo = [m for m in members if not (dest / m).exists()]
    if not todo:
        return list(members)
    if Path(str(url)).exists():                      # ZIP já baixado (plano B)
        with zipfile.ZipFile(url) as z:
            for m in todo:
                z.extract(m, dest)
        return list(members)
    try:
        from remotezip import RemoteZip
        with RemoteZip(url) as z:
            for i, m in enumerate(todo):
                z.extract(m, dest)
                if (i + 1) % 100 == 0:
                    print(f"  {i+1}/{len(todo)} arquivos")
    except Exception as e:
        print("remotezip falhou (", e, ") — baixando o ZIP completo...")
        local = DATA / Path(url).name
        if not local.exists():
            subprocess.run(["wget", "-q", "-O", str(local), url], check=True)
        with zipfile.ZipFile(local) as z:
            for m in todo:
                z.extract(m, dest)
    return list(members)


def remote_namelist(url):
    from remotezip import RemoteZip
    with RemoteZip(url) as z:
        return z.namelist()

# %% [markdown]
# ## 2. Músicas reais — FMA (`fma_small`)
#
# O `fma_small` tem 8.000 trechos de 30 s, balanceados em 8 gêneros. Usamos os metadados
# (`tracks.csv`) para dividir treino/validação/teste **por artista**.

# %%
FMA_ZIP  = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"
META_ZIP = "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"


def make_synthetic_audio(path, kind, rng, dur=30.0):
    """Só para TEST_MODE: 'real' = tons + ruído de banda larga; 'fake' = banda limitada + zumbido."""
    import soundfile as sf
    sr = 22050 if kind == "real" else 16000
    t = np.arange(int(dur * sr)) / sr
    f0 = rng.uniform(110, 440)
    y = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6))
    y = y * (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.5, 2) * t))
    y = y + 0.05 * rng.standard_normal(len(t))
    if kind != "real":
        y = y + 0.03 * np.sin(2 * np.pi * rng.uniform(5000, 7000) * t)  # artefato tonal
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, (y / np.abs(y).max() * 0.8).astype(np.float32), sr)


FMA_GENEROS = ["Electronic", "Experimental", "Folk", "Hip-Hop",
               "Instrumental", "International", "Pop", "Rock"]

tic("download_fma")
if TEST_MODE:
    rng = np.random.default_rng(SEED)
    rows = []
    for i in range(N_REAL_TRACKS):
        p = DATA / "fma" / f"{i:06d}.wav"
        make_synthetic_audio(p, "real", rng)
        rows.append(dict(track_id=i, artist_id=i // 3, genre=FMA_GENEROS[i % 8], path=str(p)))
    real = pd.DataFrame(rows)
    if GENEROS_REAIS:
        real = real[real.genre.isin(GENEROS_REAIS)].reset_index(drop=True)
else:
    extract_members(META_ZIP, ["fma_metadata/tracks.csv"], DATA)
    tracks = pd.read_csv(DATA / "fma_metadata/tracks.csv", index_col=0, header=[0, 1])
    small = tracks[tracks[("set", "subset")] == "small"]
    meta = pd.DataFrame({
        "track_id": small.index,
        "artist_id": small[("artist", "id")].values,
        "genre": small[("track", "genre_top")].values,
    })
    if GENEROS_REAIS:
        faltando = set(GENEROS_REAIS) - set(meta.genre.unique())
        assert not faltando, f"Gêneros não encontrados no fma_small: {faltando}"
        por_genero = N_REAL_TRACKS // len(GENEROS_REAIS)
        meta = (meta[meta.genre.isin(GENEROS_REAIS)]
                .groupby("genre").sample(n=por_genero, random_state=SEED))
    else:
        meta = meta.sample(n=N_REAL_TRACKS, random_state=SEED)
    meta["member"] = meta.track_id.map(lambda t: f"fma_small/{t // 1000:03d}/{t:06d}.mp3")
    extract_members(FMA_ZIP, meta.member.tolist(), DATA)
    meta["path"] = meta.member.map(lambda m: str(DATA / m))
    real = meta.drop(columns="member").reset_index(drop=True)
toc("download_fma")

# divisão por artista: 70/15/15
artists = real.artist_id.unique().copy()
np.random.default_rng(SEED).shuffle(artists)
n_art = len(artists)
split_of = {a: ("train" if i < 0.70 * n_art else "val" if i < 0.85 * n_art else "test")
            for i, a in enumerate(artists)}
real["split"] = real.artist_id.map(split_of)
real["algorithm"] = "real"
real["source"] = "real"
print(real.split.value_counts())
print(real.genre.value_counts())
real[["track_id", "artist_id", "genre", "split"]].to_csv(OUT / "musicas_reais.csv", index=False)

# %% [markdown]
# ## 3. Músicas geradas por IA — SONICS
#
# O SONICS distribui **apenas as músicas falsas** (as reais são só links do YouTube, por isso
# usamos o FMA). O arquivo `fake_songs.csv` traz a coluna `algorithm` com a versão do gerador
# (ex.: `chirp-v3.5` = Suno v3.5). Sorteamos `N_FAKE_PER_ALGO` músicas por versão.

# %%
SONICS_REPO = "awsaf49/sonics"

tic("download_sonics")
if TEST_MODE:
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for algo in ["chirp-v2", "chirp-v3", "chirp-v3.5", "udio-32", "udio-130"]:
        for j in range(N_FAKE_PER_ALGO):
            p = DATA / "sonics" / f"fake_{algo}_{j}.wav"
            make_synthetic_audio(p, "fake", rng, dur=rng.uniform(32, 120))
            rows.append(dict(track_id=f"{algo}_{j}", algorithm=algo,
                             source="suno" if algo.startswith("chirp") else "udio", path=str(p)))
    fake = pd.DataFrame(rows)
else:
    from huggingface_hub import hf_hub_download, hf_hub_url, HfApi
    csv_path = hf_hub_download(SONICS_REPO, "fake_songs.csv", repo_type="dataset",
                               local_dir=DATA / "sonics")
    fake_meta = pd.read_csv(csv_path)
    print("Colunas do fake_songs.csv:", list(fake_meta.columns))
    print(fake_meta.algorithm.value_counts())

    files = HfApi().list_repo_files(SONICS_REPO, repo_type="dataset")
    mp3s  = {Path(f).name: f for f in files if f.startswith("fake_songs/") and f.endswith(".mp3")}
    zips  = sorted(f for f in files if f.startswith("fake_songs/") and f.endswith(".zip"))
    print(f"MP3 soltos: {len(mp3s)} | partes ZIP: {len(zips)}")

    fake_meta["fname"] = fake_meta.filename.map(lambda s: Path(str(s)).name)
    fake_meta["fname"] = fake_meta.fname.map(lambda s: s if s.endswith(".mp3") else s + ".mp3")

    # índice nome-do-arquivo -> (origem, membro)
    where = {n: ("file", f) for n, f in mp3s.items()}
    try:
        for zf in zips:
            url = hf_hub_url(SONICS_REPO, zf, repo_type="dataset")
            for m in remote_namelist(url):
                if m.endswith(".mp3"):
                    where.setdefault(Path(m).name, ("zip", url, m))
    except Exception as e:
        # Plano B: baixa as partes inteiras, uma por vez, até ter músicas suficientes por gerador
        print("Leitura remota dos ZIPs falhou (", e, ") — baixando partes completas.")
        need = set(fake_meta.algorithm.unique())
        algo_of = dict(zip(fake_meta.fname, fake_meta.algorithm))
        count = {}
        for zf in zips:
            local = hf_hub_download(SONICS_REPO, zf, repo_type="dataset", local_dir=DATA / "sonics_zips")
            with zipfile.ZipFile(local) as z:
                for m in z.namelist():
                    if m.endswith(".mp3"):
                        where.setdefault(Path(m).name, ("zip", local, m))
                        a = algo_of.get(Path(m).name)
                        if a: count[a] = count.get(a, 0) + 1
            print(zf, "->", count)
            if all(count.get(a, 0) >= N_FAKE_PER_ALGO for a in need):
                break
    print("Arquivos de áudio indexados:", len(where))
    avail = fake_meta[fake_meta.fname.isin(where)]
    chosen = (avail.groupby("algorithm", group_keys=False)
                   .apply(lambda g: g.sample(n=min(N_FAKE_PER_ALGO, len(g)), random_state=SEED)))

    dest = DATA / "sonics"
    by_zip = {}
    paths = []
    for fname in chosen.fname:
        w = where[fname]
        if w[0] == "file":
            paths.append(hf_hub_download(SONICS_REPO, w[1], repo_type="dataset", local_dir=dest))
        else:
            by_zip.setdefault(w[1], []).append(w[2])
            paths.append(str(dest / w[2]))
    for url, members in by_zip.items():
        print("Extraindo", len(members), "arquivos de", url.split("/")[-1])
        extract_members(url, members, dest)
    fake = pd.DataFrame({
        "track_id": chosen.id.astype(str).values if "id" in chosen else chosen.fname.values,
        "algorithm": chosen.algorithm.values,
        "source": chosen.source.str.lower().values if "source" in chosen else
                  np.where(chosen.algorithm.str.startswith("chirp"), "suno", "udio"),
        "path": paths,
    })
toc("download_sonics")

# metade das músicas de cada gerador fica disponível para treinar o binário; a outra metade é teste
fake["split"] = "test"
for algo, g in fake.groupby("algorithm"):
    idx = g.sample(frac=0.5, random_state=SEED).index
    fake.loc[idx, "split"] = "train"
ALGOS = sorted(fake.algorithm.unique())
print(fake.groupby(["algorithm", "split"]).size().unstack())

# %% [markdown]
# ## 4. Análise exploratória
#
# Antes de extrair características, verificamos diferenças de formato entre as bases
# (taxa de amostragem original, duração e banda de frequência). Diferenças de formato são uma
# **ameaça à validade**: o modelo poderia distinguir FMA de SONICS pelo formato, não pela geração.

# %%
import soundfile as sf

def file_info(path):
    try:
        info = sf.info(path)
        return info.samplerate, info.duration
    except Exception:
        try:
            return librosa.get_samplerate(path), librosa.get_duration(path=path)
        except Exception:
            return np.nan, np.nan

allmeta = pd.concat([real.assign(track_id=real.track_id.astype(str)), fake], ignore_index=True)
info = allmeta.path.map(file_info)
allmeta["orig_sr"]  = [i[0] for i in info]
allmeta["duration"] = [i[1] for i in info]

eda = allmeta.groupby("algorithm").agg(
    n_musicas=("path", "size"),
    sr_original=("orig_sr", lambda s: ", ".join(str(int(v)) for v in sorted(s.dropna().unique()))),
    duracao_media_s=("duration", "mean"),
    duracao_min_s=("duration", "min"),
    duracao_max_s=("duration", "max"),
).round(1)
eda.to_csv(OUT / "eda_resumo.csv")
eda

# %% [markdown]
# ## 5. Carregamento, segmentação e extração de características
#
# Cada música é convertida para mono a 16 kHz e normalizada em RMS. Extraímos `SEGS_PER_TRACK`
# trechos de 10 s distribuídos ao longo da música (pulando os 10% iniciais, que costumam ser
# introdução). Por trecho calculamos:
#
# * **MFCC**: média e desvio padrão de 20 coeficientes → 40 dimensões;
# * **PANNs CNN14**: *embedding* de 2048 dimensões (entrada reamostrada para 32 kHz);
# * **rolloff 99%**: frequência abaixo da qual está 99% da energia (para a análise de banda).

# %%
SEG = SR * SEG_SECONDS

def load_segments(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    if LOWPASS_HZ:
        y = sosfiltfilt(butter(8, LOWPASS_HZ, fs=SR, output="sos"), y).astype(np.float32)
    if len(y) < SEG:
        y = np.pad(y, (0, SEG - len(y)))
    rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    y = y * (10 ** (-20 / 20) / rms)                     # -20 dBFS RMS
    start, end = int(0.1 * len(y)), len(y) - SEG
    if end <= start:
        starts = [max(0, len(y) - SEG)] * SEGS_PER_TRACK if len(y) < 2 * SEG else \
                 np.linspace(0, len(y) - SEG, SEGS_PER_TRACK).astype(int)
    else:
        starts = np.linspace(start, end, SEGS_PER_TRACK).astype(int)
    return np.stack([y[s:s + SEG] for s in starts]).astype(np.float32)


def mfcc_stats(seg):
    m = librosa.feature.mfcc(y=seg, sr=SR, n_mfcc=20)
    return np.concatenate([m.mean(1), m.std(1)])


def rolloff99(seg):
    return float(np.mean(librosa.feature.spectral_rolloff(y=seg, sr=SR, roll_percent=0.99)))


USE_PANNS = not TEST_MODE
if USE_PANNS:
    from panns_inference import AudioTagging
    panns = AudioTagging(checkpoint_path=None, device=DEVICE)

def panns_embed(segs):
    if not USE_PANNS:   # substituto barato para testar o código sem baixar o modelo
        mel = [librosa.power_to_db(librosa.feature.melspectrogram(y=s, sr=SR, n_mels=64)) for s in segs]
        return np.stack([np.concatenate([m.mean(1), m.std(1)]) for m in mel])
    x = librosa.resample(segs, orig_sr=SR, target_sr=32000)
    _, emb = panns.inference(x)
    return emb

# %%
tic("features")
records, feats_mfcc, feats_panns = [], [], []
failed = []
for i, row in allmeta.iterrows():
    try:
        segs = load_segments(row.path)
    except Exception as e:
        failed.append((row.path, str(e)[:80]))
        continue
    emb = panns_embed(segs)
    for k, s in enumerate(segs):
        records.append(dict(track_id=row.track_id, algorithm=row.algorithm, source=row.source,
                            split=row.split, seg=k, rolloff99=rolloff99(s)))
        feats_mfcc.append(mfcc_stats(s))
        feats_panns.append(emb[k])
    if (i + 1) % 200 == 0:
        print(f"{i+1}/{len(allmeta)} músicas processadas")
toc("features")

seg_df = pd.DataFrame(records)
X = {"MFCC": np.array(feats_mfcc), "PANNs": np.array(feats_panns)}
print("Trechos:", len(seg_df), "| falhas de leitura:", len(failed))
for k, v in X.items():
    print(f"{k}: {v.shape}")
pd.DataFrame(failed, columns=["path", "erro"]).to_csv(OUT / "falhas_leitura.csv", index=False)

# %% [markdown]
# ### 5.1 Figuras exploratórias

# %%
# (a) espectrogramas mel: uma música real, uma Suno e uma Udio
examples = [allmeta[allmeta.source == s].iloc[0] for s in ["real", "suno", "udio"]
            if (allmeta.source == s).any()]
fig, axes = plt.subplots(1, len(examples), figsize=(4.2 * len(examples), 3.2), sharey=True)
for ax, ex in zip(np.atleast_1d(axes), examples):
    seg = load_segments(ex.path)[1]
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=seg, sr=SR, n_mels=128), ref=np.max)
    librosa.display.specshow(S, sr=SR, x_axis="time", y_axis="mel", ax=ax, fmax=SR // 2)
    ax.set_title(f"{ex.source.upper()} ({ex.algorithm})", fontsize=10)
plt.tight_layout(); plt.savefig(FIG / "espectrogramas.png", dpi=200); plt.show()

# %%
# (b) distribuição do rolloff 99% por versão de gerador
fig, ax = plt.subplots(figsize=(6.5, 3.4))
order = ["real"] + ALGOS
ax.boxplot([seg_df.loc[seg_df.algorithm == a, "rolloff99"] for a in order], showfliers=False)
ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels(order)
ax.set_ylabel("Rolloff 99% (Hz)"); ax.grid(alpha=0.3)
plt.xticks(rotation=20)
plt.tight_layout(); plt.savefig(FIG / "rolloff.png", dpi=200); plt.show()
seg_df.groupby("algorithm").rolloff99.describe().round(0).to_csv(OUT / "rolloff_resumo.csv")

# %%
# (c) PCA dos embeddings PANNs
Z = PCA(n_components=2, random_state=SEED).fit_transform(StandardScaler().fit_transform(X["PANNs"]))
fig, ax = plt.subplots(figsize=(5.5, 4.2))
for algo in order:
    m = (seg_df.algorithm == algo).values
    ax.scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.5, label=algo)
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(markerscale=3, fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "pca_panns.png", dpi=200); plt.show()

# %% [markdown]
# ## 6. Métricas
#
# Avaliação por **música**: o escore da música é a média dos escores dos seus trechos.
# Classe positiva = música gerada por IA.

# %%
def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def tpr_at_threshold(y, s, thr):
    y, s = np.asarray(y), np.asarray(s)
    return float(np.mean(s[y == 1] > thr)), float(np.mean(s[y == 0] > thr))


def delong_test(y, s1, s2):
    """Teste de DeLong (Sun & Xu, 2014) para duas AUCs correlacionadas.
    Retorna (auc1, auc2, z, p_unilateral para H1: auc1 > auc2)."""
    y = np.asarray(y); s = np.vstack([s1, s2])
    pos, neg = s[:, y == 1], s[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    def midrank(x):
        return stats.rankdata(x)
    tx = np.array([midrank(p) for p in pos])
    ty = np.array([midrank(q) for q in neg])
    tz = np.array([midrank(np.concatenate([p, q])) for p, q in zip(pos, neg)])
    aucs = (tz[:, :m].sum(1) / m - (m + 1) / 2) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return float(aucs[0]), float(aucs[1]), float(z), float(1 - stats.norm.cdf(z))


def track_scores(mask, seg_scores):
    d = seg_df.loc[mask, ["track_id", "algorithm"]].copy()
    d["score"] = seg_scores
    return d.groupby(["track_id", "algorithm"], as_index=False).score.mean()

# %% [markdown]
# ## 7. Modelo de uma classe — OC-SVM treinada só com músicas reais
#
# Configuração fixa nesta etapa preliminar: kernel RBF, `nu = 0.05`, `gamma = "scale"`.
# O limiar do ponto de operação é o percentil 95 dos escores das músicas **reais de validação**
# (nenhuma música falsa é usada para ajustar o modelo).

# %%
tic("ocsvm")
is_real  = (seg_df.source == "real").values
tr = is_real & (seg_df.split == "train").values
va = is_real & (seg_df.split == "val").values
te_real = is_real & (seg_df.split == "test").values
te_fake = (~is_real) & (seg_df.split == "test").values

oc_rows, oc_scores, roc_data, oc_thr = [], {}, {}, {}
for feat, Xf in X.items():
    sc = StandardScaler().fit(Xf[tr])
    oc = OneClassSVM(kernel="rbf", nu=OCSVM_NU, gamma="scale").fit(sc.transform(Xf[tr]))
    score = lambda m: -oc.decision_function(sc.transform(Xf[m]))     # maior = mais anômalo
    val_t  = track_scores(va, score(va))
    thr    = np.quantile(val_t.score, 1 - FPR_TARGET)
    oc_thr[feat] = thr
    real_t = track_scores(te_real, score(te_real))
    fake_t = track_scores(te_fake, score(te_fake))
    oc_scores[feat] = pd.concat([real_t, fake_t], ignore_index=True)
    for algo in ALGOS:
        f = fake_t[fake_t.algorithm == algo]
        y = np.r_[np.zeros(len(real_t)), np.ones(len(f))]
        s = np.r_[real_t.score, f.score]
        tpr, fpr = tpr_at_threshold(y, s, thr)
        oc_rows.append(dict(features=feat, gerador=algo, n_reais=len(real_t), n_falsas=len(f),
                            AUC=roc_auc_score(y, s), EER=eer(y, s),
                            TPR_at_5FPR=tpr, FPR_real_teste=fpr))
        roc_data[(feat, algo)] = roc_curve(y, s)[:2]
toc("ocsvm")
oc_res = pd.DataFrame(oc_rows).round(3)
oc_res.to_csv(OUT / "resultados_ocsvm.csv", index=False)
oc_res

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, feat in zip(axes, X):
    for algo in ALGOS:
        fpr, tpr = roc_data[(feat, algo)]
        auc = oc_res.query("features == @feat and gerador == @algo").AUC.item()
        ax.plot(fpr, tpr, label=f"{algo} (AUC={auc:.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_title(f"OC-SVM — {feat}"); ax.set_xlabel("FPR")
    ax.legend(fontsize=7, loc="lower right")
axes[0].set_ylabel("TPR")
plt.tight_layout(); plt.savefig(FIG / "roc_ocsvm.png", dpi=200); plt.show()

# %% [markdown]
# ## 8. Classificador binário (leave-one-generator-out)
#
# Regressão logística treinada com músicas reais + **um** gerador e testada em todos.
# A diagonal da matriz é o gerador visto no treino; fora da diagonal, geradores não vistos.

# %%
tic("binario")
bin_rows, bin_scores = [], {}
for feat, Xf in X.items():
    for a_train in ALGOS:
        m_tr = tr | ((seg_df.algorithm == a_train) & (seg_df.split == "train")).values
        y_tr = (~is_real[m_tr]).astype(int)
        sc = StandardScaler().fit(Xf[m_tr])
        clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
        clf.fit(sc.transform(Xf[m_tr]), y_tr)
        prob = lambda m: clf.predict_proba(sc.transform(Xf[m]))[:, 1]
        real_t = track_scores(te_real, prob(te_real))
        fake_t = track_scores(te_fake, prob(te_fake))
        bin_scores[(feat, a_train)] = pd.concat([real_t, fake_t], ignore_index=True)
        for a_test in ALGOS:
            f = fake_t[fake_t.algorithm == a_test]
            y = np.r_[np.zeros(len(real_t)), np.ones(len(f))]
            s = np.r_[real_t.score, f.score]
            bin_rows.append(dict(features=feat, treino=a_train, teste=a_test,
                                 visto=a_train == a_test, AUC=roc_auc_score(y, s), EER=eer(y, s)))
toc("binario")
bin_res = pd.DataFrame(bin_rows).round(3)
bin_res.to_csv(OUT / "resultados_binario.csv", index=False)
bin_res.pivot_table(index=["features", "treino"], columns="teste", values="AUC")

# %%
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), constrained_layout=True)
for ax, feat in zip(axes, X):
    M = bin_res[bin_res.features == feat].pivot(index="treino", columns="teste", values="AUC")
    im = ax.imshow(M.values, vmin=0.5, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(len(M.columns))); ax.set_xticklabels(M.columns, rotation=30, fontsize=8)
    ax.set_yticks(range(len(M.index)));   ax.set_yticklabels(M.index, fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center",
                    color="w" if M.values[i, j] < 0.8 else "k", fontsize=8)
    ax.set_title(f"Binário — {feat}"); ax.set_xlabel("gerador de teste")
axes[0].set_ylabel("gerador de treino")
fig.colorbar(im, ax=axes, shrink=0.8, label="AUC")
plt.savefig(FIG / "binario_heatmap.png", dpi=200, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 9. Comparação preliminar — uma classe *vs.* binário em geradores não vistos
#
# Para cada par (gerador de treino do binário, gerador de teste não visto), comparamos as AUCs
# no **mesmo conjunto de teste** com o teste de DeLong unilateral (H1: AUC da OC-SVM > AUC do binário).
# Nesta etapa é só uma verificação de que o procedimento funciona: a amostra é pequena e há uma
# única semente.

# %%
cmp_rows = []
for feat in X:
    oc_t = oc_scores[feat].set_index(["track_id", "algorithm"]).score
    for a_train in ALGOS:
        bn_t = bin_scores[(feat, a_train)].set_index(["track_id", "algorithm"]).score
        for a_test in ALGOS:
            if a_test == a_train:
                continue
            idx = [k for k in oc_t.index if k[1] in ("real", a_test)]
            y = np.array([0 if k[1] == "real" else 1 for k in idx])
            auc_oc, auc_bin, z, p = delong_test(y, oc_t.loc[idx].values, bn_t.loc[idx].values)
            cmp_rows.append(dict(features=feat, treino_binario=a_train, teste=a_test,
                                 AUC_OCSVM=auc_oc, AUC_binario=auc_bin, z=z, p_unilateral=p))
cmp = pd.DataFrame(cmp_rows).round(4)
cmp.to_csv(OUT / "delong_ocsvm_vs_binario.csv", index=False)
print("Pares em que a OC-SVM teve AUC maior:",
      (cmp.AUC_OCSVM > cmp.AUC_binario).sum(), "de", len(cmp))
print("Pares com p < 0,05:", (cmp.p_unilateral < 0.05).sum())
cmp.groupby("features")[["AUC_OCSVM", "AUC_binario"]].mean().round(3)

# %% [markdown]
# ## 10. Análise por gênero das músicas reais de teste
#
# Se os modelos estiverem separando **estilos musicais** em vez de real *vs.* IA, alguns gêneros
# reais serão acusados como falsos com mais frequência. Para cada gênero:
#
# * `FPR_OCSVM`: fração das músicas reais desse gênero acima do limiar da OC-SVM (5% esperado);
# * `escore_binario`: probabilidade média de "falsa" dada pelos 5 binários;
# * `FPR_binario`: fração acusada como falsa pelos binários com limiar 0,5.

# %%
genre_of = dict(zip(real.track_id.astype(str), real.genre))
gen_rows = []
for feat in X:
    oc_r = oc_scores[feat][oc_scores[feat].algorithm == "real"].copy()
    oc_r["genre"] = oc_r.track_id.astype(str).map(genre_of)
    bn_r = pd.concat([bin_scores[(feat, a)][bin_scores[(feat, a)].algorithm == "real"]
                      for a in ALGOS], ignore_index=True)
    bn_r["genre"] = bn_r.track_id.astype(str).map(genre_of)
    for g, d in oc_r.groupby("genre"):
        b = bn_r[bn_r.genre == g]
        gen_rows.append(dict(features=feat, genero=g, n_teste=len(d),
                             FPR_OCSVM=float(np.mean(d.score > oc_thr[feat])),
                             escore_binario=float(b.score.mean()),
                             FPR_binario=float(np.mean(b.score > 0.5))))
gen_res = pd.DataFrame(gen_rows).round(3)
gen_res.to_csv(OUT / "analise_por_genero.csv", index=False)
gen_res.pivot(index="genero", columns="features", values=["FPR_OCSVM", "escore_binario"])

# %% [markdown]
# ## 11. Resumo e exportação

# %%
summary = {
    "experimento": dict(numero=EXPERIMENTO, nome=EXP_NOME, LOWPASS_HZ=LOWPASS_HZ,
                        GENEROS_REAIS=GENEROS_REAIS),
    "config": dict(N_REAL_TRACKS=N_REAL_TRACKS, N_FAKE_PER_ALGO=N_FAKE_PER_ALGO, SR=SR,
                   SEG_SECONDS=SEG_SECONDS, SEGS_PER_TRACK=SEGS_PER_TRACK, OCSVM_NU=OCSVM_NU,
                   SEED=SEED, TEST_MODE=TEST_MODE, DEVICE=DEVICE),
    "contagens": {
        "musicas_reais_por_split": real.split.value_counts().to_dict(),
        "musicas_reais_por_genero": real.genre.value_counts().to_dict(),
        "musicas_falsas_por_gerador": fake.algorithm.value_counts().to_dict(),
        "trechos": int(len(seg_df)),
        "falhas_leitura": len(failed),
    },
    "tempos_s": TIMINGS,
    "ocsvm_auc_media": oc_res.groupby("features").AUC.mean().round(3).to_dict(),
    "binario_auc_media_visto": bin_res[bin_res.visto].groupby("features").AUC.mean().round(3).to_dict(),
    "binario_auc_media_nao_visto": bin_res[~bin_res.visto].groupby("features").AUC.mean().round(3).to_dict(),
}
with open(OUT / "resumo.json", "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))

zip_name = f"resultados_{EXP_NOME}"
shutil.make_archive(zip_name, "zip", OUT)
if IN_COLAB:
    from google.colab import files
    files.download(zip_name + ".zip")
