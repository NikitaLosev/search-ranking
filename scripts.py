"""Общая логика решения: данные, метрика NDCG@10, сплиты, признаки, реранкеры, модели и упаковка ответа."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import itertools
import logging
import math
import re
import time
import zlib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import snowballstemmer
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)

# ── Пути и константы ──────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / 'raw'
CACHE_DIR = ROOT / 'data'
MODELS_DIR = ROOT / 'models'
OFFICIAL_PACKER = RAW_DIR / 'pack_submission.py'

KEY = ['search_id', 'item_id']
TARGET = 'target'
SPLITS = ('train', 'test')
TEXT_DTYPES = {'search_id': 'str', 'item_id': 'str', 'query': 'str', 'title': 'str'}
NA_VALUES = ['']  # Пропуском считаем только пустое поле: 'NA'/'None' в заголовках — реальный текст
CUTOFF = 10
BOOTSTRAP_CHUNK = 250
CATEGORICAL = ('category',)

TEST_START_DAY = 8
HOURS_PER_DAY = 24
HISTORY_DAYS = 7
HISTORY_WINDOW_HOURS = 192.0
STRESS_MAX_LAG = 4
HISTORY_TOLERANCE = 1e-4
PCTR_HIGH_THRESHOLD = 0.19

STALE_FIELDS = [
    'user_history_present',
    'user_views_7d',
    'user_item_views_7d',
    'user_logcat_views_7d',
    'user_logcat_view_share_7d',
    'user_logcat_median_view_price_7d',
    'price_vs_user_logcat_median_7d',
    'user_item_hours_since_view',
    'user_logcat_hours_since_view',
]
HISTORY = [
    'user_known',
    'user_history_present',
    'user_views_7d',
    'user_item_views_7d',
    'user_logcat_views_7d',
    'user_logcat_view_share_7d',
    'price_vs_user_logcat_median_7d',
    'user_item_hours_since_view',
    'user_logcat_hours_since_view',
]
SEARCH = [
    'search_size',
    'pctr_rank',
    'pctr_to_max',
    'pctr_z',
    'log_price',
    'price_rank',
    'log_price_vs_median',
    'log_age',
    'age_rank',
    'log_age_vs_median',
    'title_repeats',
]

# ── Данные ────────────────────────────────────────────────────────────────────


def file_sha256(path: Path) -> str:
    """Путь -> sha256 содержимого файла."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_split(name: str) -> pd.DataFrame:
    """Имя сплита ('train'/'test') -> DataFrame с кешем в data/<name>.parquet."""
    if name not in SPLITS:
        raise ValueError(f'read_split: неизвестный сплит {name!r}')
    cache = CACHE_DIR / f'{name}.parquet'
    if cache.exists():
        return pd.read_parquet(cache)
    frame = pd.read_csv(RAW_DIR / f'{name}.csv.gz', dtype=TEXT_DTYPES, keep_default_na=False, na_values=NA_VALUES)
    CACHE_DIR.mkdir(exist_ok=True)
    frame.to_parquet(cache, index=False)
    return frame


def read_sample_submission() -> pd.DataFrame:
    """-> шаблон ответа организаторов."""
    return pd.read_csv(
        RAW_DIR / 'sample_submission.csv', dtype={'search_id': 'str', 'item_id': 'str'}, keep_default_na=False
    )


# ── Временные сплиты и метрика NDCG@10 ───────────────────────────────────────


@dataclass(frozen=True)
class Fold:
    name: str
    train_days: tuple[int, ...]
    valid_days: tuple[int, ...]


MAIN = Fold('main', train_days=(0, 1, 2, 3), valid_days=(4,))
FOLD_A = Fold('fold_a', train_days=(0, 1, 2), valid_days=(3,))
FINAL_TRAIN_DAYS = (0, 1, 2, 3, 4)


def is_holdout(search_ids: pd.Series) -> pd.Series:
    """search_id -> True для половины выдач дня 4 (отложена в holdout), не зависит от порядка строк."""
    flags = {sid: hashlib.sha256(sid.encode()).digest()[0] % 2 == 1 for sid in pd.unique(search_ids)}
    return search_ids.map(flags).astype(bool)


def check_split(train: pd.DataFrame, valid: pd.DataFrame) -> None:
    """Проверяет отсутствие пересечения search_id и строгий временной порядок train < valid."""
    if train.empty or valid.empty:
        raise ValueError('check_split: пустая часть сплита')
    common = set(train['search_id']).intersection(valid['search_id'])
    if common:
        raise ValueError(f'check_split: {len(common)} общих выдач в train и valid')
    if train['day'].max() >= valid['day'].min():
        raise ValueError('check_split: в train есть дни не раньше valid')


def split_fold(frame: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = frame[frame['day'].isin(fold.train_days)]
    valid = frame[frame['day'].isin(fold.valid_days)]
    check_split(train, valid)
    return train, valid


def split_main(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train, valid = split_fold(frame, MAIN)
    holdout = is_holdout(valid['search_id'])
    return train, valid[~holdout], valid[holdout]


def _dcg(ranked: pd.DataFrame, k: int) -> pd.Series:
    pos = ranked.groupby('search_id', sort=False).cumcount().to_numpy()
    mask = pos < k
    top = ranked[mask]
    gain = top['target'].to_numpy() / np.log2(pos[mask] + 2)
    return pd.Series(gain, index=top['search_id'].to_numpy()).groupby(level=0).sum()


def ndcg_per_search(frame: pd.DataFrame, score: str = 'score', k: int = CUTOFF) -> pd.Series:
    """NDCG@k с линейным gain 0/1/3 и тай-брейком по item_id вверх (только активные выдачи)."""
    missing = [c for c in ('search_id', 'item_id', 'target', score) if c not in frame.columns]
    if missing:
        raise ValueError(f'ndcg: нет колонок {missing}')
    if not np.isfinite(frame[score].to_numpy(dtype=float)).all():
        raise ValueError('ndcg: score должен быть конечным числом')
    if frame.duplicated(KEY).any():
        raise ValueError('ndcg: дубликат пары search_id, item_id')
    active = frame.groupby('search_id', sort=False)['target'].transform('max') > 0
    shown = frame.loc[active, ['search_id', 'item_id', 'target', score]]
    ranked = shown.sort_values(['search_id', score, 'item_id'], ascending=[True, False, True])
    ideal = shown.sort_values(['search_id', 'target'], ascending=[True, False])
    return (_dcg(ranked, k) / _dcg(ideal, k)).rename('ndcg').rename_axis('search_id')


def ndcg_at_k(frame: pd.DataFrame, score: str = 'score', k: int = CUTOFF) -> float:
    per_search = ndcg_per_search(frame, score, k)
    if per_search.empty:
        raise ValueError('ndcg: нет активных выдач')
    return float(per_search.mean())


def ranking_metrics(frame: pd.DataFrame, score: str = 'score') -> dict[str, float]:
    """Срез поисковых метрик: NDCG@10, NDCG@3, MRR@10, HitRate@1, HitRate@3, NDCG@10 по контактам."""
    active = frame.groupby('search_id', sort=False)['target'].transform('max') > 0
    shown = frame.loc[active, ['search_id', 'item_id', 'target', score]]
    ranked = shown.sort_values(['search_id', score, 'item_id'], ascending=[True, False, True])
    pos = ranked.groupby('search_id', sort=False).cumcount()
    top10 = ranked[pos < CUTOFF].assign(rank=pos[pos < CUTOFF] + 1)
    first_pos = top10[top10['target'] > 0].groupby('search_id', sort=False)['rank'].min()
    all_sids = shown['search_id'].drop_duplicates()
    mrr = float((1.0 / first_pos).reindex(all_sids, fill_value=0.0).mean())
    hit1 = float((first_pos == 1).reindex(all_sids, fill_value=False).mean())
    hit3 = float((first_pos <= 3).reindex(all_sids, fill_value=False).mean())
    contacts = shown[shown.groupby('search_id', sort=False)['target'].transform('max') == 3]
    return {
        'ndcg@10': ndcg_at_k(shown, score, 10),
        'ndcg@3': ndcg_at_k(shown, score, 3),
        'mrr@10': mrr,
        'hit@1': hit1,
        'hit@3': hit3,
        'ndcg@10_contact': ndcg_at_k(contacts, score, 10) if not contacts.empty else float('nan'),
    }


def audit_slices(val: pd.DataFrame, train_ref: pd.DataFrame, model_score: np.ndarray) -> pd.DataFrame:
    """Аудит прироста модели над pctr по 7 критическим срезам (новые запросы/объявления, длинные выдачи, контакты, режимы)."""
    df = val.assign(_model=np.asarray(model_score, dtype=float), _base=val['pctr'].to_numpy(dtype=float))
    seen_q, seen_i = set(train_ref['query']), set(train_ref['item_id'])
    sizes = df.groupby('search_id', sort=False)['item_id'].transform('size')
    has_cnt = df.groupby('search_id', sort=False)['target'].transform('max') == 3
    high_sh = (df['pctr'] > PCTR_HIGH_THRESHOLD).groupby(df['search_id'], sort=False).transform('mean')
    pure_pctr = (high_sh == 0.0) | (high_sh == 1.0)
    slices = {
        'Все активные выдачи': np.ones(len(df), dtype=bool),
        'Длинные выдачи (30–35)': sizes.between(30, 35).to_numpy(),
        'Строго новые запросы (unseen)': (~df['query'].isin(seen_q)).to_numpy(),
        'Строго новые объявления (unseen)': (~df['item_id'].isin(seen_i)).to_numpy(),
        'Выдачи с контактом (target=3)': has_cnt.to_numpy(),
        'Чистые режимы pctr (как 90% test)': pure_pctr.to_numpy(),
        'Без истории пользователя': (df['user_history_present'].fillna(0) == 0).to_numpy(),
    }
    rows = []
    for name, mask in slices.items():
        sub = df.loc[mask]
        ps_m = ndcg_per_search(sub, '_model')
        ps_b = ndcg_per_search(sub, '_base')
        b = bootstrap_delta(ps_m, ps_b, n_resamples=4_000)
        rows.append(
            {
                'срез': name,
                'активных_выдач': len(ps_m),
                'pctr': float(ps_b.mean()),
                'модель': float(ps_m.mean()),
                'delta': b['delta'],
                'ci_low': b['ci_low'],
                'ci_high': b['ci_high'],
            }
        )
    return pd.DataFrame(rows).set_index('срез')


def bootstrap_delta(
    candidate: pd.Series, baseline: pd.Series, n_resamples: int = 10_000, seed: int = 42
) -> dict[str, float]:
    """Парный бутстрэп разницы NDCG@10 по выдачам -> delta и 95% доверительный интервал."""
    if not candidate.index.equals(baseline.index):
        raise ValueError('bootstrap_delta: разные наборы выдач')
    diff = (candidate - baseline).to_numpy()
    rng = np.random.default_rng(seed)
    means = np.concatenate(
        [
            diff[rng.integers(0, len(diff), size=(min(BOOTSTRAP_CHUNK, n_resamples - s), len(diff)))].mean(axis=1)
            for s in range(0, n_resamples, BOOTSTRAP_CHUNK)
        ]
    )
    low, high = np.quantile(means, [0.025, 0.975])
    return {'delta': float(diff.mean()), 'ci_low': float(low), 'ci_high': float(high)}


# ── Упаковка и проверка ответа организаторов ──────────────────────────────────


def load_official_packer() -> ModuleType:
    spec = importlib.util.spec_from_file_location('pack_submission', OFFICIAL_PACKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pack(predictions: pd.DataFrame, candidates: pd.DataFrame) -> str:
    packer = load_official_packer()
    return packer.pack_submission(packer.align_predictions(candidates[KEY], predictions[[*KEY, 'score']]))


def unpack_top(text: str, candidates: pd.DataFrame) -> pd.DataFrame:
    packer = load_official_packer()
    header, test_id, encoded = text.strip().split('\n')
    if header != packer.HEADER:
        raise ValueError(f'unpack_top: неизвестный заголовок {header!r}')
    ordered = candidates[packer.CANDIDATE_KEY].sort_values(packer.CANDIDATE_KEY, ignore_index=True)
    if test_id != packer.test_fingerprint(ordered):
        raise ValueError('unpack_top: другой набор кандидатов')
    sizes = ordered.groupby('search_id', sort=False).size()
    dtype = packer.INDEX_DTYPES[packer.index_format(sizes.max())]
    indices = np.frombuffer(zlib.decompress(base64.b64decode(encoded)), dtype=dtype)
    shown = np.minimum(sizes.to_numpy(), packer.CUTOFF)
    if len(indices) != shown.sum():
        raise ValueError(f'unpack_top: {len(indices)} индексов вместо {shown.sum()}')
    starts = np.repeat(np.cumsum(sizes.to_numpy()) - sizes.to_numpy(), shown)
    rows = ordered.iloc[starts + indices.astype(np.int64)]
    return rows.assign(position=np.concatenate([np.arange(n) for n in shown])).reset_index(drop=True)


def score_from_top(top: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    scored = candidates.merge(top, on=KEY, how='left', validate='one_to_one')
    scored['score'] = -scored['position'].fillna(len(top) + 1)
    return scored.drop(columns='position')


def expected_top(predictions: pd.DataFrame, k: int = CUTOFF) -> pd.DataFrame:
    ranked = predictions.sort_values(['search_id', 'score', 'item_id'], ascending=[True, False, True])
    pos = ranked.groupby('search_id').cumcount()
    return ranked[pos < k].assign(position=pos[pos < k])[[*KEY, 'position']].reset_index(drop=True)


def verify_pack(text: str, predictions: pd.DataFrame, candidates: pd.DataFrame) -> None:
    unpacked = unpack_top(text, candidates[KEY]).sort_values(KEY).reset_index(drop=True)
    expected = expected_top(predictions).sort_values(KEY).reset_index(drop=True)
    if not unpacked.equals(expected):
        raise ValueError(f'verify_pack: отличается {(unpacked != expected).any(axis=1).sum()} строк')


def build_submission(predictions: pd.DataFrame, candidates: pd.DataFrame) -> str:
    """Упаковывает прогнозы официальным скриптом и проверяет порядок обратной распаковкой."""
    text = pack(predictions, candidates)
    verify_pack(text, predictions, candidates)
    return text


# ── Эмуляция устаревшей истории (stress-фолд) и табличные признаки ───────────


def _draw_per_group(keys: pd.DataFrame, draw) -> np.ndarray:
    codes = keys.groupby(list(keys.columns), sort=False, dropna=False).ngroup().to_numpy()
    return np.asarray(draw(keys.drop_duplicates()))[codes]


def emulate_stale_history(frame: pd.DataFrame, lag: np.ndarray, seed: int = 0) -> pd.DataFrame:
    """Портит историю на lag дней (0..6), сохраняя все инварианты данных train/test."""
    if len(lag) != len(frame) or (lag < 0).any() or (lag >= HISTORY_DAYS).any():
        raise ValueError(f'emulate_stale_history: лаг должен быть в [0, {HISTORY_DAYS - 1}]')
    stale = frame.copy()
    rows = lag > 0
    if not rows.any():
        return stale
    sub, sub_lag = frame[rows], lag[rows]
    out = sub[STALE_FIELDS].copy()
    rng = np.random.default_rng(seed)
    cutoff = sub_lag * HOURS_PER_DAY
    keep = (HISTORY_DAYS - sub_lag) / HISTORY_DAYS

    item_h = out['user_item_hours_since_view'].where(out['user_item_hours_since_view'] >= cutoff)
    lc_h = np.fmin(out['user_logcat_hours_since_view'] + cutoff, item_h)
    lc_h = lc_h.where(lc_h <= HISTORY_WINDOW_HOURS)

    keys = sub[['search_id']].assign(views=out['user_views_7d'].fillna(0), share=keep)
    views = _draw_per_group(keys, lambda g: rng.binomial(g['views'].astype(int), g['share']))
    lc_keys = keys.assign(nv=views, lc=out['user_logcat_views_7d'].fillna(0), h=out['user_logcat_hours_since_view'])
    lc = _draw_per_group(
        lc_keys,
        lambda g: rng.hypergeometric(g['lc'].astype(int), (g['views'] - g['lc']).astype(int), g['nv'].astype(int)),
    )
    lc = np.where(lc_h.notna(), np.maximum(lc, 1), 0)
    views = np.maximum(views, pd.Series(lc, index=out.index).groupby(sub['search_id']).transform('max'))
    hist, lc_seen = views > 0, lc > 0

    out['user_history_present'] = np.where(out['user_history_present'].isna(), np.nan, hist.astype(float))
    out['user_views_7d'] = np.where(out['user_views_7d'].isna(), np.nan, views.astype(float))
    out['user_logcat_views_7d'] = np.where(out['user_logcat_views_7d'].isna(), np.nan, lc.astype(float))
    out['user_logcat_view_share_7d'] = np.where(hist, lc / np.maximum(views, 1), np.nan)
    out['user_logcat_hours_since_view'] = lc_h.where(lc_seen)
    for col in ('user_logcat_median_view_price_7d', 'price_vs_user_logcat_median_7d'):
        out[col] = out[col].where(lc_seen)
    item_seen = item_h.notna().to_numpy() & lc_seen
    out['user_item_views_7d'] = np.where(
        out['user_item_views_7d'].isna(), np.nan, np.where(item_seen, out['user_item_views_7d'], 0.0)
    )
    out['user_item_hours_since_view'] = item_h.where(item_seen)
    stale.loc[rows, STALE_FIELDS] = out
    return stale


def check_history(frame: pd.DataFrame) -> None:
    """Проверяет согласованность полей истории пользователя (ловит невозможные сочетания)."""
    known = frame[frame['user_history_present'].notna()]
    lc_seen = known['user_logcat_views_7d'] > 0
    item_seen = known['user_item_views_7d'] > 0
    counts = ['user_views_7d', 'user_logcat_views_7d', 'user_item_views_7d']
    problems = {
        'история != наличие просмотров': (known['user_history_present'] == 1) != (known['user_views_7d'] > 0),
        'часы логкатегории без просмотров': known['user_logcat_hours_since_view'].notna() != lc_seen,
        'логкатегория > всех просмотров': known['user_logcat_views_7d'] > known['user_views_7d'],
        'просмотр item без логкатегории': item_seen & ~lc_seen,
        'часы item без просмотра': known['user_item_hours_since_view'].notna() != item_seen,
        'дробные счетчики': (known[counts] % 1 != 0).any(axis=1),
    }
    failed = [k for k, bad in problems.items() if bad.mean() > HISTORY_TOLERANCE]
    if (known.groupby('search_id')['user_views_7d'].nunique() > 1).any():
        failed.append('user_views_7d меняется внутри выдачи')
    if failed:
        raise ValueError(f'check_history: {", ".join(failed)}')


def stress_lag_by_search(search_ids: pd.Series) -> np.ndarray:
    lags = {
        sid: int.from_bytes(hashlib.sha256(sid.encode()).digest()[1:3]) % (STRESS_MAX_LAG + 1)
        for sid in pd.unique(search_ids)
    }
    return search_ids.map(lags).to_numpy()


def make_stress(frame: pd.DataFrame) -> pd.DataFrame:
    """Копия выборки с эмулированным устареванием истории 0–4 дня."""
    lag = stress_lag_by_search(frame['search_id'])
    stale = emulate_stale_history(frame, lag).assign(history_lag=lag)
    check_history(stale)
    return stale


def _rank_in_search(values: pd.Series, search_ids: pd.Series, ascending: bool) -> pd.Series:
    return values.groupby(search_ids, sort=False).rank(ascending=ascending, pct=True)


def search_features(frame: pd.DataFrame) -> pd.DataFrame:
    sids, pctr = frame['search_id'], frame['pctr']
    lp, la = np.log1p(frame['price']), np.log(frame['item_age_days'])
    g_p = pctr.groupby(sids, sort=False)
    pmax, pstd = g_p.transform('max'), g_p.transform('std').fillna(0)
    out = pd.DataFrame(index=frame.index)
    out['search_size'] = sids.map(sids.value_counts())
    out['pctr_rank'] = _rank_in_search(pctr, sids, ascending=False)
    out['pctr_to_max'] = (pctr / pmax.where(pmax > 0)).fillna(1.0)
    out['pctr_z'] = ((pctr - g_p.transform('mean')) / pstd.where(pstd > 0)).fillna(0.0)
    out['log_price'] = lp
    out['price_rank'] = _rank_in_search(lp, sids, ascending=True)
    out['log_price_vs_median'] = lp - lp.groupby(sids, sort=False).transform('median')
    out['log_age'] = la
    out['age_rank'] = _rank_in_search(la, sids, ascending=True)
    out['log_age_vs_median'] = la - la.groupby(sids, sort=False).transform('median')
    out['title_repeats'] = frame.groupby(['search_id', 'title'], dropna=False, sort=False)['item_id'].transform('size')
    return out[SEARCH]


def score_context_columns(prefix: str) -> list[str]:
    return [
        f'{prefix}_rank_pct',
        f'{prefix}_rank_int',
        f'{prefix}_z',
        f'{prefix}_gap_max',
        f'{prefix}_diff_median',
        f'{prefix}_softmax',
        f'{prefix}_std_search',
        f'{prefix}_x_pctr_rank',
        f'{prefix}_minus_pctr_rank',
        f'{prefix}_x_pctr_prob',
        f'{prefix}_z_plus_pctr_z',
    ]


def score_context_features(frame: pd.DataFrame, score_col: str, prefix: str) -> pd.DataFrame:
    """Контекст нейросетевого скора внутри выдачи (softmax, z-score, ранги) и взаимодействия с pctr."""
    sids = frame['search_id']
    vals = frame[score_col].astype(np.float64)
    g = vals.groupby(sids, sort=False)
    smax, smean, sstd, smed = (
        g.transform('max'),
        g.transform('mean'),
        g.transform('std').fillna(0.0),
        g.transform('median'),
    )
    rank_pct = g.rank(ascending=False, pct=True)
    z = ((vals - smean) / sstd.where(sstd > 0)).fillna(0.0)
    ex = np.exp((vals - smax).clip(lower=-40.0))
    sm = ex / ex.groupby(sids, sort=False).transform('sum')

    pctr_rank = (
        frame['pctr_rank'] if 'pctr_rank' in frame.columns else _rank_in_search(frame['pctr'], sids, ascending=False)
    )
    p = frame['pctr'].astype(np.float64)
    gp = p.groupby(sids, sort=False)
    pctr_z = (
        frame['pctr_z']
        if 'pctr_z' in frame.columns
        else (
            (p - gp.transform('mean')) / gp.transform('std').fillna(0).where(gp.transform('std').fillna(0) > 0)
        ).fillna(0.0)
    )
    pctr_share = (
        frame['pctr_share']
        if 'pctr_share' in frame.columns
        else (p / gp.transform('sum').where(gp.transform('sum') > 0, 1.0))
    )

    out = pd.DataFrame(index=frame.index)
    out[f'{prefix}_rank_pct'] = rank_pct.astype(np.float32)
    out[f'{prefix}_rank_int'] = g.rank(ascending=False, method='min').astype(np.float32)
    out[f'{prefix}_z'] = z.astype(np.float32)
    out[f'{prefix}_gap_max'] = (smax - vals).astype(np.float32)
    out[f'{prefix}_diff_median'] = (vals - smed).astype(np.float32)
    out[f'{prefix}_softmax'] = sm.astype(np.float32)
    out[f'{prefix}_std_search'] = sstd.astype(np.float32)
    out[f'{prefix}_x_pctr_rank'] = (pctr_rank + rank_pct).astype(np.float32)
    out[f'{prefix}_minus_pctr_rank'] = (rank_pct - pctr_rank).astype(np.float32)
    out[f'{prefix}_x_pctr_prob'] = (pctr_share * sm).astype(np.float32)
    out[f'{prefix}_z_plus_pctr_z'] = (z + pctr_z).astype(np.float32)
    return out[score_context_columns(prefix)]


# ── Оценка гипотез и каскад ──────────────────────────────────────────────────

Predictor = Callable[[pd.DataFrame], np.ndarray]
Fitter = Callable[[pd.DataFrame], Predictor]


@dataclass(frozen=True)
class Folds:
    train: pd.DataFrame
    val: pd.DataFrame
    stress: pd.DataFrame
    holdout: pd.DataFrame
    fold_a_train: pd.DataFrame
    fold_a_val: pd.DataFrame


def make_folds(frame: pd.DataFrame) -> Folds:
    train, val, holdout = split_main(frame)
    fold_a_train, fold_a_val = split_fold(frame, FOLD_A)
    return Folds(train, val, make_stress(val), holdout, fold_a_train, fold_a_val)


def attach_neural_scores(frame: pd.DataFrame, specs: dict[str, Path | pd.DataFrame], scheme: str) -> pd.DataFrame:
    """Приклеивает OOF-скоры реранкеров строго нужной схемы (main/fold_a/final) и их контекст в выдаче."""
    if scheme not in SCHEME_COLUMNS:
        raise ValueError(f'attach_neural_scores: неизвестная схема {scheme!r}')
    src_col = SCHEME_COLUMNS[scheme]
    out = frame.copy()
    ctx_parts = []
    for prefix, src in specs.items():
        tbl = pd.read_parquet(src) if isinstance(src, Path) else src
        if src_col not in tbl.columns:
            raise ValueError(f'attach_neural_scores: в {prefix!r} нет колонки {src_col!r}')
        col_name = f'ce_{prefix}'
        if col_name in out.columns:
            out = out.drop(columns=[col_name, *[c for c in score_context_columns(prefix) if c in out.columns]])
        merged = out[KEY].merge(tbl[[*KEY, src_col]], on=KEY, how='left', validate='one_to_one')
        if merged[src_col].isna().any():
            raise ValueError(
                f'attach_neural_scores: пропуски {src_col} для {prefix!r} ({merged[src_col].isna().sum()})'
            )
        out[col_name] = merged[src_col].to_numpy(dtype=np.float32)
        ctx_parts.append(score_context_features(out, col_name, prefix))
    return pd.concat([out, *ctx_parts], axis=1) if ctx_parts else out


def make_neural_folds(frame: pd.DataFrame, specs: dict[str, Path | pd.DataFrame]) -> Folds:
    """Собирает Folds с жесткой изоляцией схем: main/val/stress/holdout берут ce_main, fold_a — строго ce_fold_a."""
    main_tr, main_val, main_ho = split_main(attach_neural_scores(frame, specs, 'main'))
    fa_df = frame[frame['day'].isin((*FOLD_A.train_days, *FOLD_A.valid_days))]
    fa_tr, fa_val = split_fold(attach_neural_scores(fa_df, specs, 'fold_a'), FOLD_A)
    return Folds(main_tr, main_val, make_stress(main_val), main_ho, fa_tr, fa_val)


def score_folds(fit: Fitter, folds: Folds, with_holdout: bool = False) -> dict[str, pd.DataFrame]:
    def _score(df, pred):
        s = np.asarray(pred(df), dtype=float)
        if s.shape != (len(df),):
            raise ValueError(f'score_folds: форма {s.shape} != ({len(df)},)')
        return df[[*KEY, TARGET]].assign(score=s)

    predict = fit(folds.train)
    scored = {'val': _score(folds.val, predict), 'stress': _score(folds.stress, predict)}
    if with_holdout:
        scored['holdout'] = _score(folds.holdout, predict)
    scored['fold_a'] = _score(folds.fold_a_val, fit(folds.fold_a_train))
    return scored


def summarize(scored: dict[str, pd.DataFrame], reference: dict[str, pd.Series] | None = None):
    per_search = {split: ndcg_per_search(df) for split, df in scored.items()}
    metrics = {f'ndcg_{s}': float(v.mean()) for s, v in per_search.items()}
    for split, values in per_search.items():
        if reference and split in reference:
            metrics.update({f'{k}_{split}': v for k, v in bootstrap_delta(values, reference[split]).items()})
    return metrics, per_search


def cascade_rerank(search_ids: pd.Series, stage1: np.ndarray, stage2: np.ndarray, k: int) -> np.ndarray:
    """Двухэтапный каскад: stage1 отбирает top-k внутри выдачи, stage2 переупорядочивает только эти top-k."""
    if k <= 0:
        raise ValueError(f'cascade_rerank: k должно быть > 0, получено {k}')
    s1 = pd.Series(np.asarray(stage1, dtype=np.float64), index=search_ids.index)
    s2 = pd.Series(np.asarray(stage2, dtype=np.float64), index=search_ids.index)
    rank1 = s1.groupby(search_ids, sort=False).rank(ascending=False, method='first')
    g2 = s2.groupby(search_ids, sort=False)
    span = (g2.transform('max') - g2.transform('min')).where((g2.transform('max') - g2.transform('min')) > 0, 1.0)
    unit = ((s2 - g2.transform('min')) / span).to_numpy()
    return np.where((rank1 <= k).to_numpy(), 100.0 + unit, -rank1.to_numpy())


# ── Текстовые признаки V1 и V2 (IDF строго по дням 0-2) ──────────────────────

TOKEN = re.compile(r'[0-9a-zа-я]+')
NUMBERS = re.compile(r'\d+')
CYRILLIC = re.compile(r'[а-я]')
LATIN = re.compile(r'[a-z]')
TEXT_FIT_DAYS = (0, 1, 2)
TFIDF_MIN_DF = 3
CHUNK = 500_000
_STEMMER = snowballstemmer.stemmer('russian')
_CYR2LAT = str.maketrans(
    {
        'а': 'a',
        'б': 'b',
        'в': 'v',
        'г': 'g',
        'д': 'd',
        'е': 'e',
        'ж': 'zh',
        'з': 'z',
        'и': 'i',
        'й': 'i',
        'к': 'k',
        'л': 'l',
        'м': 'm',
        'н': 'n',
        'о': 'o',
        'п': 'p',
        'р': 'r',
        'с': 's',
        'т': 't',
        'у': 'u',
        'ф': 'f',
        'х': 'h',
        'ц': 'ts',
        'ч': 'ch',
        'ш': 'sh',
        'щ': 'shch',
        'ъ': '',
        'ы': 'i',
        'ь': '',
        'э': 'e',
        'ю': 'yu',
        'я': 'ya',
    }
)
_PHONETIC = (
    ('ph', 'f'),
    ('ck', 'k'),
    ('oo', 'u'),
    ('ee', 'i'),
    ('y', 'i'),
    ('w', 'v'),
    ('x', 'ks'),
    ('q', 'k'),
    ('c', 'k'),
)
KW_ACCESSORY = ('чехол', 'стекло', 'коробк', 'зарядк', 'кабел', 'ремешок', 'накладк', 'бампер', 'пленк', 'держател')
KW_PARTS = ('запчаст', 'разбор', 'сломан', 'неисправ', 'не работ', 'дефект', 'битый', 'разбит', 'донор')
KW_COMMERCIAL = ('опт', 'под заказ', 'аренд', 'прокат', 'скупк', 'куплю', 'выкуп', 'обмен', 'рассрочк', 'в наличии')
KW_PROMO = ('оригинал', 'новый', 'новая', 'новые', 'новое', 'люкс', 'реплик', 'копия')
KW_USED = ('б/у', ' б у ', ' бу ')

LEXICAL = ['lex_coverage', 'lex_idf_coverage', 'lex_jaccard', 'lex_bm25', 'lex_digit_match', 'lex_title_tokens']
TEXT = [*LEXICAL, 'tfidf_word_cos', 'tfidf_char_cos']
TEXT_V2_PAIR = [
    'lex_stem_coverage',
    'lex_stem_idf_coverage',
    'lex_stem_jaccard',
    'lex_stem_bm25',
    'lex_translit_coverage',
    'lex_num_match_ratio',
    'lex_num_mismatch_cnt',
    'lex_num_exact_all',
    'lex_title_num_cnt',
    'lex_query_in_title',
    'lex_title_startswith_q',
    'lex_first_qtok_in_title',
    'lex_first_qtok_pos',
    'lex_bigram_match',
    'lex_extra_title_tokens',
    'lex_query_tokens',
    'lex_query_chars',
    'lex_title_chars',
    'lex_len_ratio',
    'lex_cross_script',
    'lex_has_hidden',
    'kw_accessory_extra',
    'kw_parts_extra',
    'kw_commercial_extra',
    'kw_promo_extra',
    'kw_used_extra',
]
TEXT_V2 = [*TEXT_V2_PAIR, 'tfidf_translit_char_cos', 'title_search_centroid_cos']
BASE_FEATURES = [
    'pctr',
    'pctr_rank',
    'pctr_to_max',
    'pctr_z',
    *TEXT,
    *[c for c in SEARCH if not c.startswith('pctr')],
    *[c for c in HISTORY if c != 'user_known'],
    'user_known',
    'category',
]
V2_TEXT_FEATURES = [*BASE_FEATURES, *TEXT_V2]


def normalize(text: str | float) -> str:
    return '' if pd.isna(text) else str(text).lower().replace('ё', 'е')


def tokenize(text: str | float) -> list[str]:
    return [t for t in TOKEN.findall(normalize(text)) if len(t) > 1 or t.isdigit()]


def transliterate(text: str | float) -> str:
    s = normalize(text).translate(_CYR2LAT)
    for a, b in _PHONETIC:
        s = s.replace(a, b)
    return s


def _fit_idf_from_lists(token_lists: list[list[str]]) -> tuple[dict[str, float], float]:
    df = Counter(t for toks in token_lists for t in set(toks))
    n = max(len(token_lists), 1)
    idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
    return idf, max(float(np.mean([len(toks) for toks in token_lists])) if token_lists else 1.0, 1.0)


def _tfidf_pair_cos(frame: pd.DataFrame, fit_texts: pd.Series, analyzer: str, prep: Callable) -> np.ndarray:
    ngrams = (3, 5) if analyzer == 'char_wb' else (1, 1)
    vec = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngrams,
        min_df=TFIDF_MIN_DF,
        sublinear_tf=True,
        token_pattern=TOKEN.pattern if analyzer == 'word' else None,
    ).fit(fit_texts.drop_duplicates().map(prep))
    qc, qu = pd.factorize(frame['query'].map(prep))
    tc, tu = pd.factorize(frame['title'].map(prep))
    qm, tm = vec.transform(qu), vec.transform(tu)
    cos = np.empty(len(frame), dtype=np.float32)
    for s in range(0, len(frame), CHUNK):
        p = slice(s, s + CHUNK)
        cos[p] = np.asarray(qm[qc[p]].multiply(tm[tc[p]]).sum(axis=1)).ravel()
    return cos


def build_text_features(frame: pd.DataFrame, fit_titles: pd.Series) -> pd.DataFrame:
    idf, avg_len = _fit_idf_from_lists([tokenize(t) for t in fit_titles.drop_duplicates()])
    qt = {q: tokenize(q) for q in frame['query'].drop_duplicates()}
    tt = {t: tokenize(t) for t in frame['title'].drop_duplicates()}
    rows = []
    for q, t in zip(frame['query'], frame['title']):
        qset, counts = set(qt[q]), Counter(tt[t])
        matched = [w for w in qset if w in counts]
        digs = [w for w in qset if any(ch.isdigit() for ch in w)]
        norm = 1.2 * (0.25 + 0.75 * len(tt[t]) / avg_len)
        bm25 = sum(idf.get(w, 0.0) * counts[w] * 2.2 / (counts[w] + norm) for w in matched)
        idf_tot = sum(idf.get(w, 0.0) for w in qset)
        rows.append(
            (
                len(matched) / len(qset) if qset else np.nan,
                sum(idf.get(w, 0.0) for w in matched) / idf_tot if idf_tot else np.nan,
                len(matched) / len(qset | counts.keys()) if qset else np.nan,
                bm25,
                float(np.mean([w in counts for w in digs])) if digs else np.nan,
                float(len(tt[t])),
            )
        )
    out = pd.DataFrame(rows, columns=LEXICAL, index=frame.index)
    out['tfidf_word_cos'] = _tfidf_pair_cos(frame, fit_titles, 'word', normalize)
    out['tfidf_char_cos'] = _tfidf_pair_cos(frame, fit_titles, 'char_wb', normalize)
    return pd.concat([frame[KEY], out[TEXT]], axis=1)


def read_text_features(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    cache = CACHE_DIR / 'text_features.parquet'
    if cache.exists():
        return pd.read_parquet(cache)
    both = pd.concat([train, test], ignore_index=True)
    out = build_text_features(both, train.loc[train['day'].isin(TEXT_FIT_DAYS), 'title'])
    out.to_parquet(cache, index=False)
    return out


def _stem_dict(raw_map: dict[str, list[str]]) -> dict[str, list[str]]:
    vocab = sorted({w for ws in raw_map.values() for w in ws})
    st = dict(zip(vocab, _STEMMER.stemWords(vocab), strict=True))
    return {k: [st[w] for w in ws] for k, ws in raw_map.items()}


def _prep_v2(series: pd.Series, is_title: bool) -> dict:
    uniq = series.drop_duplicates().tolist()
    norms = {x: normalize(x) for x in uniq}
    stems = _stem_dict({x: tokenize(x) for x in uniq})
    out = {}
    for x in uniq:
        n, st = norms[x], stems[x]
        tr = TOKEN.findall(transliterate(x))
        pad = f' {n} '
        kw = tuple(
            any(w in (pad if kws is KW_USED else n) for w in kws)
            for kws in (KW_ACCESSORY, KW_PARTS, KW_COMMERCIAL, KW_PROMO, KW_USED)
        ) + ('[скрыто]' in n,)
        hc, hl = bool(CYRILLIC.search(n)), bool(LATIN.search(n))
        sc = 1 if (hc and not hl) else (2 if (hl and not hc) else 0)
        out[x] = (n, st, set(tr) if is_title else tr, set(NUMBERS.findall(n)), set(itertools.pairwise(st)), sc, kw)
    return out


def title_search_centroid_cosine(frame: pd.DataFrame, fit_titles: pd.Series) -> np.ndarray:
    """Точный leave-one-out косинус заголовка с суммой остальных заголовков той же выдачи."""
    if frame.empty:
        return np.empty(0, dtype=np.float32)
    vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=TFIDF_MIN_DF, sublinear_tf=True).fit(
        fit_titles.drop_duplicates().map(normalize)
    )
    tc, tu = pd.factorize(frame['title'].map(normalize))
    tm = vec.transform(tu)
    sc, _ = pd.factorize(frame['search_id'], sort=False)
    n, ns = len(frame), int(sc.max()) + 1
    r2s = sparse.csr_matrix((np.ones(n, dtype=np.float32), (sc, np.arange(n))), shape=(ns, n))
    r2t = sparse.csr_matrix((np.ones(n, dtype=np.float32), (np.arange(n), tc)), shape=(n, len(tu)))
    sums = (r2s @ r2t) @ tm
    sum_sq = np.asarray(sums.multiply(sums).sum(axis=1)).ravel()
    t_sq = np.asarray(tm.multiply(tm).sum(axis=1)).ravel()
    cos = np.empty(n, dtype=np.float32)
    for s in range(0, n, CHUNK):
        p = slice(s, s + CHUNK)
        dot_all = np.asarray(tm[tc[p]].multiply(sums[sc[p]]).sum(axis=1)).ravel()
        tsq = t_sq[tc[p]]
        denom = np.sqrt(tsq * np.maximum(sum_sq[sc[p]] - 2.0 * dot_all + tsq, 0.0))
        cos[p] = np.divide(dot_all - tsq, denom, out=np.zeros_like(dot_all, dtype=np.float32), where=denom > 1e-5)
    return cos


def build_text_v2_features(frame: pd.DataFrame, fit_titles: pd.Series) -> pd.DataFrame:
    fit_stems = _stem_dict({t: tokenize(t) for t in fit_titles.drop_duplicates()})
    idf, avg_len = _fit_idf_from_lists(list(fit_stems.values()))
    qi, ti = _prep_v2(frame['query'], False), _prep_v2(frame['title'], True)
    rows = []
    for q, t in zip(frame['query'], frame['title']):
        qn, qs, qtr, qnum, qbg, qsc, qkw = qi[q]
        tn, ts, ttr, tnum, tbg, tsc, tkw = ti[t]
        qset, tc = set(qs), Counter(ts)
        matched = [w for w in qset if w in tc]
        norm = 1.2 * (0.25 + 0.75 * len(ts) / avg_len)
        bm25 = sum(idf.get(w, 0.0) * tc[w] * 2.2 / (tc[w] + norm) for w in matched)
        idf_tot = sum(idf.get(w, 0.0) for w in qset)
        qtr_set = set(qtr)
        nhits = sum(1 for x in qnum if x in tnum)
        f_in = (1.0 if qs[0] in tc else 0.0) if qs else np.nan
        f_pos = (ts.index(qs[0]) / max(len(ts), 1) if qs[0] in tc else 1.0) if qs else np.nan
        rows.append(
            (
                len(matched) / len(qset) if qset else np.nan,
                sum(idf.get(w, 0.0) for w in matched) / idf_tot if idf_tot else np.nan,
                len(matched) / len(qset | tc.keys()) if qset else np.nan,
                bm25,
                sum(1 for w in qtr_set if w in ttr) / len(qtr_set) if qtr_set else np.nan,
                nhits / len(qnum) if qnum else np.nan,
                float(len(tnum - qnum)),
                float(nhits == len(qnum)) if qnum else np.nan,
                float(len(tnum)),
                float(bool(qn) and qn in tn),
                float(bool(qn) and (tn.startswith(qn) or (bool(qs) and bool(ts) and ts[0] == qs[0]))),
                f_in,
                f_pos,
                len(qbg & tbg) / len(qbg) if qbg else np.nan,
                float(len(tc.keys() - qset)),
                float(len(qs)),
                float(len(qn)),
                float(len(tn)),
                len(tn) / max(len(qn), 1),
                float(qsc > 0 and tsc > 0 and qsc != tsc),
                float(tkw[5]),
                float(tkw[0] and not qkw[0]),
                float(tkw[1] and not qkw[1]),
                float(tkw[2] and not qkw[2]),
                float(tkw[3] and not qkw[3]),
                float(tkw[4] and not qkw[4]),
            )
        )
    out = pd.DataFrame(rows, columns=TEXT_V2_PAIR, index=frame.index, dtype=np.float32)
    out['tfidf_translit_char_cos'] = _tfidf_pair_cos(frame, fit_titles, 'char_wb', transliterate)
    out['title_search_centroid_cos'] = title_search_centroid_cosine(frame, fit_titles)
    return pd.concat([frame[KEY], out[TEXT_V2]], axis=1)


def read_text_v2_features(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    cache = CACHE_DIR / 'text_features_v2.parquet'
    if cache.exists():
        return pd.read_parquet(cache)
    both = pd.concat([train, test], ignore_index=True)
    out = build_text_v2_features(both, train.loc[train['day'].isin(TEXT_FIT_DAYS), 'title'])
    out.to_parquet(cache, index=False)
    return out


# ── Кросс-энкодеры, дистилляция и OOF-контроль ────────────────────────────────

SCHEME_COLUMNS = {'main': 'ce_main', 'fold_a': 'ce_fold_a', 'final': 'ce_final'}
SCHEME_DAYS = {
    'main': (0, 1, 2, 3, 4, 8, 9, 10, 11, 12),
    'fold_a': (0, 1, 2, 3),
    'final': (0, 1, 2, 3, 4, 8, 9, 10, 11, 12),
}
OOF_SCHEMES = {
    'main': {'train_days': (0, 1, 2, 3), 'apply_days': (4, 8, 9, 10, 11, 12)},
    'fold_a': {'train_days': (0, 1, 2), 'apply_days': (3,)},
    'final': {'train_days': (0, 1, 2, 3, 4), 'apply_days': (8, 9, 10, 11, 12)},
}


def check_scores(scores: pd.DataFrame, pairs: pd.DataFrame, scheme: str) -> None:
    if scheme not in SCHEME_COLUMNS:
        raise ValueError(f'check_scores: неизвестная схема {scheme!r}')
    col = SCHEME_COLUMNS[scheme]
    if col not in scores.columns or scores.duplicated(KEY).any():
        raise ValueError(f'check_scores: нет колонки {col!r} или дубликаты пар')
    merged = pairs[[*KEY, 'day']].merge(scores[[*KEY, col]], on=KEY, how='left', validate='one_to_one')
    exp = merged['day'].isin(SCHEME_DAYS[scheme])
    if (exp & merged[col].isna()).any() or (~exp & merged[col].notna()).any():
        raise ValueError(f'check_scores: покрытие дней не совпадает со схемой {scheme}')


def check_no_leak(train: pd.DataFrame, column: str, ceiling: float = 0.40) -> pd.Series:
    by_day = (
        train[[*KEY, TARGET, 'day']].assign(score=train[column]).groupby('day').apply(ndcg_at_k, include_groups=False)
    )
    best = float(by_day[by_day.index.isin(FINAL_TRAIN_DAYS)].max())
    if best > ceiling:
        raise ValueError(f'check_no_leak: подозрительный NDCG@10 {best:.4f} > {ceiling}')
    return by_day


def read_cross_encoder(
    train: pd.DataFrame,
    test: pd.DataFrame,
    scheme: str = 'main',
    path: Path = CACHE_DIR / 'ce_scores_bge.parquet',
    name: str = 'ce_score',
) -> pd.Series:
    scores = pd.read_parquet(path)
    pairs = pd.concat([train[[*KEY, 'day']], test[[*KEY, 'day']]], ignore_index=True)
    check_scores(scores, pairs, scheme)
    return scores.set_index(KEY)[SCHEME_COLUMNS[scheme]].rename(name)


def format_context_title(frame: pd.DataFrame) -> pd.Series:
    """Заголовок + стабильные метаданные (категория, цена, отношение к медиане, возраст — без pctr и истории)."""
    price = frame['price'].to_numpy(dtype=np.float64)
    lp = np.log1p(np.maximum(price, 0.0))
    ratio = np.exp(
        np.clip(
            lp
            - pd.Series(lp, index=frame.index).groupby(frame['search_id'], sort=False).transform('median').to_numpy(),
            -4.0,
            4.0,
        )
    )
    age, cats, titles = (
        frame['item_age_days'].to_numpy(dtype=np.float64),
        frame['category'].to_numpy(),
        frame['title'].fillna('').to_numpy(),
    )
    return pd.Series(
        [
            f'{t} | кат:{c} цена:{"0" if p <= 0 else round(p)} ({r:.2f}x) возр:{"<1д" if a < 1 else f"{a:.0f}д"}'
            for t, p, r, a, c in zip(titles, price, ratio, age, cats, strict=True)
        ],
        index=frame.index,
        dtype='object',
    )


@dataclass(frozen=True)
class TrainConfig:
    model_name: str
    max_length: int = 64
    searches_per_batch: int = 16
    grad_accum: int = 2
    lr: float = 2e-5
    weight_decay: float = 0.01
    epochs: int = 1
    warmup_share: float = 0.08
    temperature: float = 1.0
    predict_batch: int = 2048
    seed: int = 42


def listwise_softmax_loss(logits, targets, group_sizes: list[int], temperature: float = 1.0):
    import torch
    import torch.nn.functional as F

    scaled, losses, off = logits.float() / temperature, [], 0
    for sz in group_sizes:
        g = targets[off : off + sz].float()
        if g.sum() > 0:
            losses.append(-((g / g.sum()) * F.log_softmax(scaled[off : off + sz], dim=0)).sum())
        off += sz
    return torch.stack(losses).mean() if losses else scaled.sum() * 0.0


def distillation_listwise_loss(
    student_logits, teacher_logits, targets, group_sizes: list[int], alpha: float = 0.7, temperature: float = 2.0
):
    import torch
    import torch.nn.functional as F

    s, t, kls, cls, off = student_logits.float(), teacher_logits.float(), [], [], 0
    for sz in group_sizes:
        if sz > 1:
            kls.append(
                F.kl_div(
                    F.log_softmax(s[off : off + sz] / temperature, dim=0),
                    F.softmax(t[off : off + sz] / temperature, dim=0),
                    reduction='sum',
                )
                * (temperature**2)
            )
        g = torch.clamp(targets[off : off + sz].float(), min=0.0)
        if g.sum() > 0:
            cls.append(-((g / g.sum()) * F.log_softmax(s[off : off + sz], dim=0)).sum())
        off += sz
    kl_term = torch.stack(kls).mean() if kls else s.sum() * 0.0
    return (alpha * kl_term + (1.0 - alpha) * torch.stack(cls).mean()) if cls else kl_term


def _pad_batch(id_lists: list[list[int]], pad_id: int):
    import torch

    ml = max(len(x) for x in id_lists)
    ids = torch.full((len(id_lists), ml), pad_id, dtype=torch.long)
    mask = torch.zeros((len(id_lists), ml), dtype=torch.long)
    for i, seq in enumerate(id_lists):
        L = len(seq)
        ids[i, :L], mask[i, :L] = torch.tensor(seq, dtype=torch.long), 1
    return ids, mask


def _bucket_batches(groups: list[np.ndarray], all_ids: list[list[int]], bs: int, rng: np.random.Generator):
    lens = np.array([max(len(all_ids[i]) for i in g) for g in groups], dtype=np.float32)
    idx = np.argsort(lens + rng.uniform(-2.0, 2.0, size=len(groups)), kind='mergesort')
    batches = [[groups[i] for i in idx[s : s + bs]] for s in range(0, len(idx), bs)]
    return [batches[i] for i in rng.permutation(len(batches))]


def _groups_from_frame(frame: pd.DataFrame, active_only: bool = True) -> tuple[pd.DataFrame, list[np.ndarray]]:
    df = active_searches(frame) if active_only else frame
    df = df.reset_index(drop=True)
    codes = pd.factorize(df['search_id'], sort=False)[0]
    order = np.argsort(codes, kind='mergesort')
    splits = np.flatnonzero(np.diff(codes[order])) + 1
    return df, (np.split(order, splits) if len(order) else [])


def _pretok_encoder(ta: np.ndarray, tb: np.ndarray, tok, max_len: int) -> list[list[int]]:
    codes, uniq = pd.factorize(pd.MultiIndex.from_arrays([ta, tb]), sort=False)
    ua, ub = [u[0] for u in uniq], [u[1] for u in uniq]
    uids = []
    for s in range(0, len(ua), 100_000):
        uids.extend(
            tok(
                ua[s : s + 100_000],
                ub[s : s + 100_000],
                truncation=True,
                max_length=max_len,
                padding=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )['input_ids']
        )
    return [uids[c] for c in codes]


def _train_listwise_loop(model, params, all_ids, targets, groups, cfg: TrainConfig, pad_id: int, loss_fn, teacher=None):
    import torch
    from transformers import get_cosine_schedule_with_warmup

    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(cfg.seed)
    n_batches = math.ceil(len(groups) / cfg.searches_per_batch)
    total_steps = max(1, math.ceil(cfg.epochs * n_batches / cfg.grad_accum))
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = get_cosine_schedule_with_warmup(opt, int(cfg.warmup_share * total_steps), total_steps)
    model.train()
    opt.zero_grad(set_to_none=True)
    gstep, rloss, rcnt, t0 = 0, 0.0, 0, time.time()
    for epoch in range(cfg.epochs):
        batches = _bucket_batches(groups, all_ids, cfg.searches_per_batch, rng)
        for sidx, bg in enumerate(batches, start=1):
            gsizes = [len(g) for g in bg]
            fidx = np.concatenate(bg)
            ids, mask = _pad_batch([all_ids[i] for i in fidx], pad_id)
            ids, mask = ids.cuda(non_blocking=True), mask.cuda(non_blocking=True)
            ty = torch.from_numpy(targets[fidx]).cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(input_ids=ids, attention_mask=mask)
                logits = out.logits.squeeze(-1) if hasattr(out, 'logits') else out
                loss = loss_fn(
                    logits,
                    ty,
                    gsizes,
                    torch.from_numpy(teacher[fidx]).cuda(non_blocking=True) if teacher is not None else None,
                )
                (loss / cfg.grad_accum).backward()
            rloss += float(loss.item())
            rcnt += 1
            if sidx % cfg.grad_accum == 0 or sidx == len(batches):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
                if gstep % 100 == 0 or gstep == total_steps:
                    logger.info(
                        'ep %d step %d/%d | loss %.4f | lr %.2e | %.0fs',
                        epoch,
                        gstep,
                        total_steps,
                        rloss / max(rcnt, 1),
                        sched.get_last_lr()[0],
                        time.time() - t0,
                    )
                    rloss, rcnt = 0.0, 0
    model.eval()


def train_encoder_reranker(
    train_frame: pd.DataFrame,
    cfg: TrainConfig,
    *,
    text_b: str = 'title',
    revision: str | None = None,
    save_dir: Path | None = None,
):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(cfg.seed)
    tok = AutoTokenizer.from_pretrained(cfg.model_name, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name, revision=revision, num_labels=1, ignore_mismatched_sizes=True
    ).cuda()
    df, groups = _groups_from_frame(train_frame, active_only=True)
    targets = df[TARGET].to_numpy(dtype=np.float32)
    all_ids = _pretok_encoder(df['query'].fillna('').to_numpy(), df[text_b].fillna('').to_numpy(), tok, cfg.max_length)
    _train_listwise_loop(
        model,
        list(model.parameters()),
        all_ids,
        targets,
        groups,
        cfg,
        tok.pad_token_id or 0,
        lambda lg, y, gs, _: listwise_softmax_loss(lg, y, gs, cfg.temperature),
    )
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        # Сохраняем в fp16 (~58 MB для rubert-tiny2 вместо 116 MB), чтобы веса укладывались в лимит GitHub 100 MB
        model.to(torch.float16).save_pretrained(save_dir)
        model.to(torch.float32)
        tok.save_pretrained(save_dir)
    return model, tok


def predict_encoder_reranker(
    model,
    tok,
    frame: pd.DataFrame,
    *,
    text_b: str = 'title',
    max_length: int = 64,
    batch_size: int = 2048,
    dedup: bool = True,
) -> np.ndarray:
    import torch

    dev = next((p.device for p in model.parameters()), torch.device('cpu'))
    use_cuda = dev.type == 'cuda'
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
    model.eval()
    ta, tb = frame['query'].fillna('').to_numpy(), frame[text_b].fillna('').to_numpy()
    if dedup:
        codes, uniq = pd.factorize(pd.MultiIndex.from_arrays([ta, tb]), sort=False)
        ua, ub = np.array([u[0] for u in uniq], dtype=object), np.array([u[1] for u in uniq], dtype=object)
    else:
        codes, ua, ub = None, ta, tb
    order = np.argsort(
        np.fromiter((len(a) + len(b) for a, b in zip(ua, ub, strict=True)), dtype=np.int32, count=len(ua)),
        kind='mergesort',
    )
    out = np.empty(len(ua), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            enc = tok(
                ua[idx].tolist(),
                ub[idx].tolist(),
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors='pt',
            )
            if use_cuda:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    lg = model(
                        input_ids=enc['input_ids'].cuda(non_blocking=True),
                        attention_mask=enc['attention_mask'].cuda(non_blocking=True),
                    ).logits
            else:
                lg = model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask']).logits
            out[idx] = (lg[:, 1] if (lg.ndim == 2 and lg.shape[-1] > 1) else lg.squeeze(-1)).float().cpu().numpy()
    return out[codes] if dedup else out


def train_distilled_student(
    train_frame: pd.DataFrame,
    teacher_col: str,
    cfg: TrainConfig,
    *,
    text_b: str = 'title',
    alpha: float = 0.7,
    distill_temp: float = 2.0,
    revision: str | None = None,
    save_dir: Path | None = None,
):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(cfg.seed)
    tok = AutoTokenizer.from_pretrained(cfg.model_name, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name, revision=revision, num_labels=1, ignore_mismatched_sizes=True
    ).cuda()
    df, groups = _groups_from_frame(train_frame, active_only=False)
    all_ids = _pretok_encoder(df['query'].fillna('').to_numpy(), df[text_b].fillna('').to_numpy(), tok, cfg.max_length)
    _train_listwise_loop(
        model,
        list(model.parameters()),
        all_ids,
        df[TARGET].to_numpy(dtype=np.float32),
        groups,
        cfg,
        tok.pad_token_id or 0,
        lambda lg, y, gs, th: distillation_listwise_loss(lg, th, y, gs, alpha, distill_temp),
        teacher=df[teacher_col].to_numpy(dtype=np.float32),
    )
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.to(torch.float16).save_pretrained(save_dir)
        model.to(torch.float32)
        tok.save_pretrained(save_dir)
    return model, tok


def run_oof_scheme(
    pairs: pd.DataFrame, scheme: str, fit_predict: Callable, parts_dir: Path, *, save_full_dir: Path | None = None
) -> pd.DataFrame:
    """Out-of-fold скоринг по дням со строгим запретом пересечения fit_days & score_days и переиспользованием фолдов."""
    parts_dir.mkdir(parents=True, exist_ok=True)
    tr, ap = OOF_SCHEMES[scheme]['train_days'], OOF_SCHEMES[scheme]['apply_days']
    tasks = [(tuple(d for d in tr if d != day), (day,), None) for day in tr] + [(tr, ap, save_full_dir)]
    frames = []
    for fit_days, score_days, sdir in tasks:
        if set(fit_days) & set(score_days):
            raise ValueError(f'run_oof_scheme: утечка fit={fit_days}, score={score_days}')
        fstr, sstr = ''.join(map(str, sorted(fit_days))), ''.join(map(str, sorted(score_days)))
        path = parts_dir / f'fit_{fstr}__score_{sstr}.parquet'
        if not path.exists():
            needed = pairs.loc[pairs['day'].isin(score_days), KEY]
            for cand in sorted(parts_dir.glob(f'fit_{fstr}__score_*.parquet')):
                m = needed.merge(pd.read_parquet(cand), on=KEY, how='left', validate='one_to_one')
                if m['score'].notna().all():
                    m.to_parquet(path, index=False)
                    break
        if path.exists():
            frames.append(pd.read_parquet(path))
            continue
        t0 = time.time()
        fit_df, score_df = pairs[pairs['day'].isin(fit_days)], pairs[pairs['day'].isin(score_days)]
        preds = np.asarray(fit_predict(fit_df, score_df, sdir), dtype=np.float32)
        part = score_df[KEY].assign(score=preds)
        part.to_parquet(path, index=False)
        logger.info('OOF %s: %d rows in %.1fs', path.name, len(part), time.time() - t0)
        frames.append(part)
    combined = pd.concat(frames, ignore_index=True).rename(columns={'score': f'ce_{scheme}'})
    if combined.duplicated(KEY).any():
        raise ValueError(f'run_oof_scheme({scheme}): дубликаты пар')
    return combined


# ── Модели 2-го уровня (CatBoost, LightGBM, XGBoost, SetRank) и блендинг ─────


def active_searches(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame.groupby('search_id', sort=False)[TARGET].transform('max') > 0]


def sort_by_search(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values('search_id', kind='mergesort')


def group_sizes_in_order(frame: pd.DataFrame) -> np.ndarray:
    sids = frame['search_id'].to_numpy()
    if len(sids) == 0:
        return np.empty(0, dtype=np.int32)
    ch = np.flatnonzero(sids[1:] != sids[:-1]) + 1
    starts = np.concatenate([[0], ch])
    if len(starts) != frame['search_id'].nunique():
        raise ValueError('group_sizes_in_order: строки одной выдачи не идут подряд')
    return (np.concatenate([ch, [len(sids)]]) - starts).astype(np.int32)


def normalize_within_search(scores: np.ndarray, search_ids: pd.Series, method: str = 'zscore') -> np.ndarray:
    s = pd.Series(np.asarray(scores, dtype=np.float64), index=search_ids.index)
    g = s.groupby(search_ids, sort=False)
    if method == 'raw':
        return s.to_numpy()
    if method == 'rank':
        return g.rank(pct=True).to_numpy()
    if method == 'zscore':
        std = g.transform('std').fillna(0.0)
        return ((s - g.transform('mean')) / std.where(std > 0)).fillna(0.0).to_numpy()
    if method == 'softmax':
        ex = np.exp((s - g.transform('max')).clip(lower=-40.0))
        return (ex / ex.groupby(search_ids, sort=False).transform('sum')).to_numpy()
    if method == 'rrf':
        return (1.0 / (10.0 + g.rank(ascending=False, method='average'))).to_numpy()
    raise ValueError(f'normalize_within_search: неизвестный метод {method!r}')


def blend_predictions(
    score_list: list[np.ndarray], search_ids: pd.Series, weights: list[float] | None = None, method: str = 'zscore'
) -> np.ndarray:
    w = [1.0 / len(score_list)] * len(score_list) if weights is None else list(weights)
    return sum(wi * normalize_within_search(sc, search_ids, method) for wi, sc in zip(w, score_list, strict=True))


def _prep_cb(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    m = frame[cols].copy()
    for c in CATEGORICAL:
        if c in cols:
            m[c] = m[c].astype(str)
    return m


def _prep_cat(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    m = frame[cols].copy()
    for c in CATEGORICAL:
        if c in cols:
            m[c] = m[c].astype('category')
    return m


def fit_catboost_ranker(
    train_part: pd.DataFrame,
    cols: list[str],
    *,
    loss: str = 'YetiRank',
    iterations: int = 800,
    depth: int = 6,
    learning_rate: float = 0.05,
    l2_leaf_reg: float = 10.0,
    random_seed: int = 42,
    task_type: str = 'CPU',
    save_path: Path | None = None,
):
    from catboost import CatBoostRanker, Pool

    part = sort_by_search(active_searches(train_part))
    pool = Pool(
        _prep_cb(part, cols),
        part[TARGET].to_numpy(dtype=np.float32),
        group_id=part['search_id'].to_numpy(),
        cat_features=[c for c in CATEGORICAL if c in cols],
    )
    model = CatBoostRanker(
        loss_function=loss,
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        l2_leaf_reg=l2_leaf_reg,
        random_seed=random_seed,
        task_type=task_type,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
    ).fit(pool)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(save_path))
    return model, lambda df: model.predict(_prep_cb(df, cols))


def fit_lightgbm_ranker(
    train_part: pd.DataFrame,
    cols: list[str],
    *,
    objective: str = 'rank_xendcg',
    n_estimators: int = 350,
    learning_rate: float = 0.03,
    num_leaves: int = 31,
    min_child_samples: int = 300,
    colsample_bytree: float = 0.65,
    subsample: float = 0.8,
    reg_lambda: float = 20.0,
    reg_alpha: float = 1.0,
    random_state: int = 42,
    save_path: Path | None = None,
):
    import lightgbm as lgb

    part = sort_by_search(active_searches(train_part))
    model = lgb.LGBMRanker(
        objective=objective,
        label_gain=[0, 1, 2, 3],
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        colsample_bytree=colsample_bytree,
        subsample=subsample,
        subsample_freq=1,
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
        random_state=random_state,
        deterministic=True,
        force_row_wise=True,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        _prep_cat(part, cols),
        part[TARGET].to_numpy(dtype=np.int32),
        group=group_sizes_in_order(part),
        categorical_feature=[c for c in CATEGORICAL if c in cols],
    )
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.booster_.save_model(str(save_path))
    return model, lambda df: model.predict(_prep_cat(df, cols))


def load_lightgbm_ranker(save_path: Path, cols: list[str]):
    """Путь к txt-чекпоинту LightGBM -> (Booster, predictor)."""
    import lightgbm as lgb

    booster = lgb.Booster(model_file=str(save_path))
    return booster, lambda df: booster.predict(_prep_cat(df, cols))


def fit_xgboost_ranker(
    train_part: pd.DataFrame,
    cols: list[str],
    *,
    objective: str = 'rank:ndcg',
    n_estimators: int = 400,
    learning_rate: float = 0.03,
    max_depth: int = 5,
    min_child_weight: float = 50.0,
    colsample_bytree: float = 0.65,
    subsample: float = 0.8,
    reg_lambda: float = 25.0,
    reg_alpha: float = 2.0,
    random_state: int = 42,
    device: str = 'cuda',
    save_path: Path | None = None,
):
    import xgboost as xgb

    part = sort_by_search(active_searches(train_part))
    model = xgb.XGBRanker(
        objective=objective,
        ndcg_exp_gain=False,
        lambdarank_num_pair_per_sample=10,
        lambdarank_pair_method='topk',
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_child_weight=min_child_weight,
        colsample_bytree=colsample_bytree,
        subsample=subsample,
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
        tree_method='hist',
        device=device,
        enable_categorical=True,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(_prep_cat(part, cols), part[TARGET].to_numpy(dtype=np.float32), group=group_sizes_in_order(part))
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(save_path))
    return model, lambda df: model.predict(_prep_cat(df, cols))


@dataclass(frozen=True)
class SlateConfig:
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    dropout: float = 0.15
    lr: float = 1e-3
    weight_decay: float = 1e-2
    epochs: int = 12
    batch_searches: int = 128
    seed: int = 42


def _make_setrank_net(in_dim: int, n_cats: int, cfg: SlateConfig):
    import torch
    from torch import nn

    class SetRank(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(max(n_cats + 2, 2), 16)
            self.proj = nn.Sequential(
                nn.Linear(in_dim + 16, cfg.d_model), nn.LayerNorm(cfg.d_model), nn.GELU(), nn.Dropout(cfg.dropout)
            )
            layer = nn.TransformerEncoderLayer(
                cfg.d_model,
                cfg.n_heads,
                cfg.d_model * 2,
                cfg.dropout,
                activation='gelu',
                batch_first=True,
                norm_first=True,
            )
            self.enc = nn.TransformerEncoder(layer, num_layers=cfg.n_layers, enable_nested_tensor=False)
            self.head = nn.Sequential(
                nn.LayerNorm(cfg.d_model),
                nn.Linear(cfg.d_model, cfg.d_model // 2),
                nn.GELU(),
                nn.Linear(cfg.d_model // 2, 1),
            )

        def forward(self, x, c, pad):
            return self.head(
                self.enc(self.proj(torch.cat([x, self.emb(c)], dim=-1)), src_key_padding_mask=pad)
            ).squeeze(-1)

    return SetRank()


def _setrank_predictor(model, stats: dict, dev) -> Predictor:
    import torch

    num_cols, med, q01, q99 = stats['num_cols'], stats['med'], stats['q01'], stats['q99']
    mean, std, nan_cols, cats = stats['mean'], stats['std'], stats['nan_cols'], stats['cats']

    def predict(frame: pd.DataFrame) -> np.ndarray:
        v = frame[num_cols].to_numpy(dtype=np.float32)
        nf = np.isnan(v[:, nan_cols]).astype(np.float32) if nan_cols else np.empty((len(v), 0), dtype=np.float32)
        xp = np.concatenate([(np.clip(np.where(np.isfinite(v), v, med), q01, q99) - mean) / std, nf], axis=1).astype(
            np.float32
        )
        cp = (
            frame['category'].astype(str).map(cats).fillna(0).to_numpy(dtype=np.int64)
            if cats
            else np.zeros(len(v), dtype=np.int64)
        )
        codes = pd.factorize(frame['search_id'], sort=False)[0]
        order = np.argsort(codes, kind='mergesort')
        pgs = np.split(order, np.flatnonzero(np.diff(codes[order])) + 1) if len(order) else []
        out = np.empty(len(frame), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(pgs), 256):
                bg = pgs[s : s + 256]
                ml, bs = max(len(g) for g in bg), len(bg)
                bx = np.zeros((bs, ml, xp.shape[1]), dtype=np.float32)
                bc = np.zeros((bs, ml), dtype=np.int64)
                bm = np.ones((bs, ml), dtype=bool)
                for i, g in enumerate(bg):
                    L = len(g)
                    bx[i, :L], bc[i, :L], bm[i, :L] = xp[g], cp[g], False
                preds = (
                    model(torch.from_numpy(bx).to(dev), torch.from_numpy(bc).to(dev), torch.from_numpy(bm).to(dev))
                    .cpu()
                    .numpy()
                )
                for i, g in enumerate(bg):
                    out[g] = preds[i, : len(g)]
        return out

    return predict


def load_slate_transformer(path: Path, *, device: str = 'cuda'):
    """Загружает сохраненный SetRank Slate Transformer (.pt) -> (model, predict)."""
    import torch

    dev = torch.device(device if (device == 'cuda' and torch.cuda.is_available()) else 'cpu')
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    cfg = ckpt['cfg']
    in_dim = len(ckpt['num_cols']) + len(ckpt['nan_cols'])
    model = _make_setrank_net(in_dim, len(ckpt['cats']), cfg).to(dev)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, _setrank_predictor(model, ckpt, dev)


def measure_latency_ms(predict: Predictor, frame: pd.DataFrame, *, n_searches: int = 500, repeats: int = 3) -> float:
    """Медианная задержка инференса в мс на 1 поисковую выдачу (после 1 прогрева)."""
    sids = pd.unique(frame['search_id'])[:n_searches]
    sub = frame[frame['search_id'].isin(sids)].reset_index(drop=True)
    _ = predict(sub)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = predict(sub)
        times.append((time.perf_counter() - t0) * 1000.0 / len(sids))
    return float(np.median(times))


def path_size_mb(path: Path) -> float:
    """Размер файла или папки чекпоинта в МБ."""
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file()) / (1024 * 1024)


def fit_slate_transformer(
    train_part: pd.DataFrame,
    cols: list[str],
    *,
    cfg: SlateConfig = SlateConfig(),
    device: str = 'cuda',
    save_path: Path | None = None,
):
    """Permutation-equivariant SetRank Slate Transformer (self-attention поверх всей выдачи, ListNet 0/1/3)."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = torch.device(device if (device == 'cuda' and torch.cuda.is_available()) else 'cpu')
    num_cols = [c for c in cols if c not in CATEGORICAL]
    part, groups = _groups_from_frame(train_part, active_only=True)

    raw = part[num_cols].to_numpy(dtype=np.float32)
    med = np.where(np.isfinite(np.nanmedian(raw, axis=0)), np.nanmedian(raw, axis=0), 0.0).astype(np.float32)
    filled = np.where(np.isfinite(raw), raw, med)
    q01, q99 = (
        np.quantile(filled, 0.005, axis=0).astype(np.float32),
        np.quantile(filled, 0.995, axis=0).astype(np.float32),
    )
    cl = np.clip(filled, q01, q99)
    mean, std = (
        cl.mean(axis=0).astype(np.float32),
        np.where(cl.std(axis=0) > 1e-6, cl.std(axis=0), 1.0).astype(np.float32),
    )
    nan_cols = np.flatnonzero(np.isnan(raw).any(axis=0)).tolist()
    cats = (
        {c: i + 1 for i, c in enumerate(sorted(part['category'].astype(str).unique()))}
        if 'category' in part.columns
        else {}
    )
    nf = np.isnan(raw[:, nan_cols]).astype(np.float32) if nan_cols else np.empty((len(raw), 0), dtype=np.float32)
    X = np.concatenate([(cl - mean) / std, nf], axis=1).astype(np.float32)
    cidx = (
        part['category'].astype(str).map(cats).fillna(0).to_numpy(dtype=np.int64)
        if cats
        else np.zeros(len(part), dtype=np.int64)
    )
    y = part[TARGET].to_numpy(dtype=np.float32)

    model = _make_setrank_net(X.shape[1], len(cats), cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, cfg.epochs * math.ceil(len(groups) / cfg.batch_searches)), eta_min=cfg.lr * 0.05
    )

    model.train()
    for _ in range(cfg.epochs):
        perm = rng.permutation(len(groups))
        for s in range(0, len(perm), cfg.batch_searches):
            bg = [groups[i] for i in perm[s : s + cfg.batch_searches]]
            ml, bs = max(len(g) for g in bg), len(bg)
            bx = np.zeros((bs, ml, X.shape[1]), dtype=np.float32)
            bc = np.zeros((bs, ml), dtype=np.int64)
            bm = np.ones((bs, ml), dtype=bool)
            by = np.zeros((bs, ml), dtype=np.float32)
            for i, g in enumerate(bg):
                L = len(g)
                bx[i, :L], bc[i, :L], bm[i, :L], by[i, :L] = X[g], cidx[g], False, y[g]
            tx, tc, tm, ty = (
                torch.from_numpy(bx).to(dev),
                torch.from_numpy(bc).to(dev),
                torch.from_numpy(bm).to(dev),
                torch.from_numpy(by).to(dev),
            )
            lg = model(tx, tc, tm).masked_fill(tm, -1e9)
            loss = -((ty / ty.sum(dim=1, keepdim=True).clamp(min=1e-6)) * F.log_softmax(lg, dim=1)).sum(dim=1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    model.eval()
    stats = {
        'num_cols': num_cols,
        'med': med,
        'q01': q01,
        'q99': q99,
        'mean': mean,
        'std': std,
        'nan_cols': nan_cols,
        'cats': cats,
        'cfg': cfg,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'state_dict': model.state_dict(), **stats}, save_path)
    return model, _setrank_predictor(model, stats, dev)


def run_neural_cli(
    model_kind: str,
    schemes: list[str],
    *,
    epochs: int = 1,
    lr: float = 2e-5,
    seed: int = 42,
    with_context: bool = False,
    save_weights: bool = True,
    parts_dir: Path = Path('/content/ce_parts'),
) -> Path:
    """Единый CLI-прогон OOF-реранкеров (bge / rumodernbert / distill) с проверками покрытия и анти-утечки."""
    import json

    import torch
    from huggingface_hub import HfApi

    train, test = read_split('train'), read_split('test').assign(**{TARGET: -1})
    cols = [*KEY, 'day', 'query', 'title', 'category', 'price', 'item_age_days', 'pctr', TARGET]
    pairs = pd.concat([train[cols], test[cols]], ignore_index=True)
    pairs['query'], pairs['title'] = pairs['query'].fillna(''), pairs['title'].fillna('')

    if model_kind == 'bge':
        model_name = 'BAAI/bge-reranker-v2-m3'
        rev = HfApi().model_info(model_name).sha
        if with_context:
            pairs['context_title'] = format_context_title(pairs)
        tb = 'context_title' if with_context else 'title'
        cfg = TrainConfig(
            model_name=model_name,
            max_length=96 if with_context else 64,
            searches_per_batch=16,
            grad_accum=2,
            lr=lr,
            epochs=epochs,
            predict_batch=4096,
            seed=seed,
        )
        pdir = parts_dir / (f'bge_m3_ctx_ep{epochs}' if with_context else f'bge_m3_ep{epochs}')

        def _fp(fit_df, score_df, sdir):
            m, tok = train_encoder_reranker(fit_df, cfg, text_b=tb, revision=rev, save_dir=sdir)
            p = predict_encoder_reranker(
                m, tok, score_df, text_b=tb, max_length=cfg.max_length, batch_size=cfg.predict_batch, dedup=True
            )
            del m
            torch.cuda.empty_cache()
            return p

        out_path = CACHE_DIR / ('ce_scores_bge_ctx.parquet' if with_context else 'ce_scores_bge.parquet')
        save_root = MODELS_DIR / ('bge_reranker_v2_m3_ctx' if with_context else 'bge_reranker_v2_m3')
    elif model_kind == 'rumodernbert':
        model_name = 'n-bor1sov/RuModernBERT-base-reranker-ru'
        rev = HfApi().model_info(model_name).sha
        if with_context:
            pairs['context_title'] = format_context_title(pairs)
        tb = 'context_title' if with_context else 'title'
        cfg = TrainConfig(
            model_name=model_name,
            max_length=96 if with_context else 64,
            searches_per_batch=16,
            grad_accum=2,
            lr=lr,
            epochs=epochs,
            predict_batch=2048,
            seed=seed,
        )
        pdir = parts_dir / f'rumodernbert_{"ctx" if with_context else "txt"}_ep{epochs}'

        def _fp(fit_df, score_df, sdir):
            m, tok = train_encoder_reranker(fit_df, cfg, text_b=tb, revision=rev, save_dir=sdir)
            p = predict_encoder_reranker(
                m, tok, score_df, text_b=tb, max_length=cfg.max_length, batch_size=cfg.predict_batch, dedup=True
            )
            del m
            torch.cuda.empty_cache()
            return p

        out_path = CACHE_DIR / 'ce_scores_rumodernbert.parquet'
        save_root = MODELS_DIR / 'rumodernbert_reranker'
    elif model_kind == 'distill':
        model_name = 'cointegrated/rubert-tiny2'
        rev = HfApi().model_info(model_name).sha
        if with_context:
            pairs['context_title'] = format_context_title(pairs)
        tb = 'context_title' if with_context else 'title'
        bge = pd.read_parquet(CACHE_DIR / 'ce_scores_bge.parquet')
        second_p = CACHE_DIR / 'ce_scores_rumodernbert.parquet'
        second = pd.read_parquet(second_p) if second_p.exists() else None
        cfg = TrainConfig(
            model_name=model_name,
            max_length=88 if with_context else 64,
            searches_per_batch=64,
            grad_accum=1,
            lr=lr,
            epochs=epochs,
            predict_batch=4096,
            seed=seed,
        )
        sframes = {}
        for sc in schemes:
            col = f'ce_{sc}'
            th = bge.loc[bge[col].notna(), [*KEY, col]].rename(columns={col: '_b'})
            if second is not None and col in second.columns:
                th = th.merge(
                    second[[*KEY, col]].rename(columns={col: '_q'}), on=KEY, how='left', validate='one_to_one'
                )
                zb = normalize_within_search(th['_b'].to_numpy(), th['search_id'], 'zscore')
                zq = normalize_within_search(th['_q'].to_numpy(), th['search_id'], 'zscore')
                th['teacher'] = (0.5 * zb + 0.5 * zq).astype(np.float32)
            else:
                th['teacher'] = normalize_within_search(th['_b'].to_numpy(), th['search_id'], 'zscore').astype(
                    np.float32
                )
            sp = pairs.merge(th[[*KEY, 'teacher']], on=KEY, how='left', validate='one_to_one')

            def _fp_distill(fit_df, score_df, sdir):
                m, tok = train_distilled_student(fit_df, 'teacher', cfg, text_b=tb, revision=rev, save_dir=sdir)
                p = predict_encoder_reranker(
                    m, tok, score_df, text_b=tb, max_length=cfg.max_length, batch_size=cfg.predict_batch
                )
                del m
                torch.cuda.empty_cache()
                return p

            sdir = (MODELS_DIR / 'rubert_tiny2_distilled') if (sc == 'final' and save_weights) else None
            # Отдельная папка на каждую схему, чтобы фолды fold_a не переиспользовали учителя из main.
            pdir_sc = parts_dir / f'distill_rubert_{"ctx" if with_context else "txt"}_{sc}_ep{epochs}'
            sframes[sc] = run_oof_scheme(sp, sc, _fp_distill, pdir_sc, save_full_dir=sdir)

        scores = pairs[KEY].copy()
        for df in sframes.values():
            scores = scores.merge(df, on=KEY, how='left', validate='one_to_one')
        tr_merged = pairs.loc[pairs['day'] < 8, [*KEY, 'day', TARGET]].merge(
            scores, on=KEY, how='left', validate='one_to_one'
        )
        meta: dict = {
            'model': model_name,
            'revision': rev,
            'epochs': epochs,
            'lr': lr,
            'schemes': schemes,
            'teachers': ['bge', 'rumodernbert'] if second is not None else ['bge'],
        }
        for sc in sframes:
            check_scores(scores, pairs, sc)
            by_day = check_no_leak(tr_merged[tr_merged[f'ce_{sc}'].notna()], f'ce_{sc}')
            logger.info('NDCG@10 by day (%s): %s', f'ce_{sc}', by_day.round(4).to_dict())
            if sc == 'main':
                d4 = tr_merged[tr_merged['day'] == 4]
                meta['val_ndcg'] = round(
                    ndcg_at_k(d4[~is_holdout(d4['search_id'])].rename(columns={'ce_main': 'score'})), 5
                )
                logger.info('>>> %s distilled val NDCG@10 = %.4f', model_name, meta['val_ndcg'])
        out_path = CACHE_DIR / 'ce_scores_distill.parquet'
        scores.to_parquet(out_path, index=False)
        meta['sha256'] = file_sha256(out_path)
        out_path.with_suffix('.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        return out_path
    else:
        raise ValueError(f'run_neural_cli: неизвестный тип модели {model_kind!r}')

    sframes = {}
    for sc in schemes:
        sdir = save_root if (sc == 'final' and save_weights) else None
        sframes[sc] = run_oof_scheme(pairs, sc, _fp, pdir, save_full_dir=sdir)
    scores = pairs[KEY].copy()
    for df in sframes.values():
        scores = scores.merge(df, on=KEY, how='left', validate='one_to_one')
    tr_merged = pairs.loc[pairs['day'] < 8, [*KEY, 'day', TARGET]].merge(
        scores, on=KEY, how='left', validate='one_to_one'
    )
    meta = {
        'model': model_name,
        'revision': rev,
        'epochs': epochs,
        'lr': lr,
        'schemes': schemes,
        'with_context': with_context,
    }
    for sc in sframes:
        check_scores(scores, pairs, sc)
        by_day = check_no_leak(tr_merged[tr_merged[f'ce_{sc}'].notna()], f'ce_{sc}')
        logger.info('NDCG@10 by day (%s): %s', f'ce_{sc}', by_day.round(4).to_dict())
        if sc == 'main':
            d4 = tr_merged[tr_merged['day'] == 4]
            meta['val_ndcg'] = round(
                ndcg_at_k(d4[~is_holdout(d4['search_id'])].rename(columns={'ce_main': 'score'})), 5
            )
            logger.info('>>> %s val NDCG@10 = %.4f', model_name, meta['val_ndcg'])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out_path, index=False)
    meta['sha256'] = file_sha256(out_path)
    out_path.with_suffix('.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return out_path


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Обучение OOF нейросетевых реранкеров')
    parser.add_argument('--model', choices=['bge', 'rumodernbert', 'distill'], required=True)
    parser.add_argument('--schemes', nargs='+', default=['main', 'fold_a', 'final'])
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--with-context', action='store_true')
    parser.add_argument('--save-weights', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
    run_neural_cli(
        args.model,
        args.schemes,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        with_context=args.with_context,
        save_weights=args.save_weights,
    )
