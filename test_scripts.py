"""Интеграционные и инвариантные тесты общей логики решения (scripts.py и tracking.py)."""

import math
import sqlite3

import numpy as np
import pandas as pd
import pytest
import torch

import scripts
import tracking


def _ndcg_by_definition(frame: pd.DataFrame) -> float:
    """Независимый эталон NDCG@10 перебором по тексту условия (gain 0/1/3, тай-брейк item_id вверх)."""
    values = []
    for _, grp in frame.groupby('search_id'):
        rows = list(zip(grp['score'], grp['item_id'], grp['target'], strict=True))
        if max(t for *_, t in rows) == 0:
            continue
        ranked = sorted(rows, key=lambda r: (-r[0], r[1]))[:10]
        ideal = sorted((t for *_, t in rows), reverse=True)[:10]
        dcg = sum(t / math.log2(i + 1) for i, (*_, t) in enumerate(ranked, start=1))
        idcg = sum(t / math.log2(i + 1) for i, t in enumerate(ideal, start=1))
        values.append(dcg / idcg)
    return sum(values) / len(values)


def _make_searches(seed: int, n_searches: int = 50) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for s in range(n_searches):
        size = int(rng.integers(1, 20))
        parts.append(
            pd.DataFrame(
                {
                    'search_id': f'{rng.integers(2**40):024x}',
                    'item_id': [f'{i:024x}' for i in rng.choice(2**40, size=size, replace=False)],
                    'target': rng.choice([0, 0, 0, 1, 3], size=size),
                    'score': rng.integers(0, 4, size=size).astype(float),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_ndcg_matches_definition_ties_order_and_bad_inputs(seed):
    frame = _make_searches(seed)
    assert scripts.ndcg_at_k(frame) == pytest.approx(_ndcg_by_definition(frame))
    assert scripts.ndcg_at_k(frame.sample(frac=1.0, random_state=seed + 10)) == pytest.approx(scripts.ndcg_at_k(frame))
    # Тай-брейк при равных скорах: лексикографически меньший item_id выше
    tie = pd.DataFrame({'search_id': 's', 'item_id': ['b', 'a'], 'target': [3, 0], 'score': [1.0, 1.0]})
    assert scripts.ndcg_at_k(tie) == pytest.approx(3 / math.log2(3) / 3)
    rm = scripts.ranking_metrics(tie)
    assert rm['hit@1'] == 0.0 and rm['hit@3'] == 1.0 and rm['mrr@10'] == pytest.approx(0.5)
    with pytest.raises(ValueError, match='конечным'):
        scripts.ndcg_at_k(tie.assign(score=[np.nan, 1.0]))
    with pytest.raises(ValueError, match='дубликат'):
        scripts.ndcg_at_k(pd.concat([tie, tie.iloc[:1]]))


def test_bootstrap_delta_matches_normal_ci_and_rejects_mismatch():
    rng = np.random.default_rng(7)
    idx = [f's{i}' for i in range(2_000)]
    base = pd.Series(rng.uniform(0, 1, len(idx)), index=idx)
    cand = base + rng.normal(0.01, 0.2, len(idx))
    diff = cand - base
    hw = 1.96 * diff.std(ddof=0) / math.sqrt(len(diff))
    res = scripts.bootstrap_delta(cand, base, n_resamples=4_000)
    assert res['delta'] == pytest.approx(diff.mean())
    assert res['ci_low'] == pytest.approx(diff.mean() - hw, abs=0.15 * hw)
    assert res['ci_high'] == pytest.approx(diff.mean() + hw, abs=0.15 * hw)
    with pytest.raises(ValueError, match='разные'):
        scripts.bootstrap_delta(base, base.rename({'s0': 'other'}))


def test_official_pack_unpack_roundtrip_and_corruption_detection():
    frame = _make_searches(seed=3, n_searches=60)
    text = scripts.build_submission(frame[[*scripts.KEY, 'score']], frame[scripts.KEY])
    top = scripts.unpack_top(text, frame[scripts.KEY])
    restored = scripts.score_from_top(top, frame.drop(columns='score'))
    assert scripts.ndcg_at_k(restored) == pytest.approx(scripts.ndcg_at_k(frame))
    flipped = frame.assign(score=-frame['score'])
    with pytest.raises(ValueError, match='отличается'):
        scripts.verify_pack(text, flipped[[*scripts.KEY, 'score']], frame[scripts.KEY])
    with pytest.raises(ValueError):
        scripts.pack(frame.iloc[1:], frame[scripts.KEY])


def test_temporal_splits_and_real_protocol_invariants():
    rng = np.random.default_rng(0)
    sids = [f'{i:024x}' for i in rng.choice(2**40, size=1_000, replace=False)]
    synth = pd.DataFrame(
        {
            'search_id': np.repeat(sids, 3),
            'item_id': ['a', 'b', 'c'] * len(sids),
            'day': np.repeat(rng.integers(0, 5, size=len(sids)), 3),
        }
    )
    tr, val, ho = scripts.split_main(synth)
    assert set(tr['day']) == {0, 1, 2, 3} and set(val['day']) == set(ho['day']) == {4}
    assert not (set(val['search_id']) & set(ho['search_id']))
    # Инвариантность holdout к порядку строк
    shuf = synth.sample(frac=1.0, random_state=5)
    assert set(synth.loc[scripts.is_holdout(synth['search_id']), 'search_id']) == set(
        shuf.loc[scripts.is_holdout(shuf['search_id']), 'search_id']
    )
    with pytest.raises(ValueError, match='не раньше'):
        scripts.check_split(synth[synth['day'] == 4], synth[synth['day'] == 3])
    # Проверка на реальных кешированных данных, если доступны
    if (scripts.CACHE_DIR / 'train.parquet').exists():
        real = scripts.read_split('train')
        r_tr, r_val, r_ho = scripts.split_main(real)
        assert not (set(r_tr['search_id']) & set(r_val['search_id']))
        assert not (set(r_val['search_id']) & set(r_ho['search_id']))


def test_make_stress_preserves_history_invariants():
    nan = np.nan
    frame = pd.DataFrame(
        {
            'search_id': ['s1', 's1', 's2', 's3'],
            'user_history_present': [1.0, 1.0, 1.0, 0.0],
            'user_views_7d': [70.0, 70.0, 1.0, 0.0],
            'user_logcat_views_7d': [7.0, 7.0, 1.0, 0.0],
            'user_logcat_view_share_7d': [0.1, 0.1, 1.0, nan],
            'user_logcat_hours_since_view': [4.0, 4.0, 150.0, nan],
            'user_logcat_median_view_price_7d': [100.0, 100.0, 50.0, nan],
            'price_vs_user_logcat_median_7d': [0.5, -0.5, 0.1, nan],
            'user_item_views_7d': [2.0, 1.0, 0.0, 0.0],
            'user_item_hours_since_view': [5.0, 30.0, nan, nan],
        }
    )
    stale = scripts.emulate_stale_history(frame, np.array([1, 1, 2, 0]), seed=0)
    scripts.check_history(stale)
    # Просмотр item 5 ч назад забыт при лаге 1 день; логкатегория 150+48 > 192 ч забыта при лаге 2 дня
    assert stale['user_item_views_7d'].iloc[0] == 0.0
    assert stale['user_logcat_views_7d'].iloc[2] == 0.0
    stress = scripts.make_stress(frame)
    scripts.check_history(stress)
    assert set(stress['history_lag']).issubset(set(range(scripts.STRESS_MAX_LAG + 1)))


def test_text_v2_search_and_score_context_end_to_end(monkeypatch):
    monkeypatch.setattr(scripts, 'TFIDF_MIN_DF', 1)
    frame = pd.DataFrame(
        {
            'search_id': ['s1', 's1', 's1', 's2'],
            'item_id': ['a', 'b', 'c', 'd'],
            'query': ['айфон 13', 'айфон 13', 'айфон 13', 'чехол iphone 13'],
            'title': ['iPhone 13 128gb', 'iPhone 13 128gb', 'Чехол на iPhone 14', 'Чехол iphone 13'],
            'pctr': [0.3, 0.1, 0.2, 0.05],
            'price': [40000, 39990, 500, 0],
            'item_age_days': [0.5, 5.0, 20.0, 1.0],
            'ce_score': [2.5, 1.0, -1.5, 0.0],
        }
    )
    tv2 = scripts.build_text_v2_features(frame, frame['title'])
    assert tv2['lex_num_exact_all'].tolist() == [1.0, 1.0, 0.0, 1.0]
    assert tv2['kw_accessory_extra'].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert tv2['tfidf_translit_char_cos'].iloc[0] > 0.2
    assert tv2['title_search_centroid_cos'].iloc[3] == 0.0 and tv2['title_search_centroid_cos'].iloc[0] > 0.5

    sf = scripts.search_features(frame)
    assert sf['title_repeats'].tolist() == [2, 2, 1, 1]
    assert sf['pctr_rank'].iloc[0] == pytest.approx(1.0 / 3.0)

    sc = scripts.score_context_features(frame, 'ce_score', 'ce')
    assert sc.loc[:2, 'ce_softmax'].sum() == pytest.approx(1.0)
    assert sc['ce_rank_int'].tolist() == [1.0, 2.0, 3.0, 1.0]


def test_cascade_rerank_group_contiguity_and_blending():
    frame = pd.DataFrame({'search_id': ['s'] * 5, 'item_id': ['a', 'b', 'c', 'd', 'e'], 'target': [0, 1, 0, 3, 0]})
    s1 = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    s2 = np.array([1.0, 4.0, 0.5, 9.0, 0.0])
    # При k=2 переупорядочиваются только {a, b}, хвост {c, d, e} не может подняться выше
    c2 = scripts.cascade_rerank(frame['search_id'], s1, s2, k=2)
    assert frame.assign(score=c2).sort_values(['score', 'item_id'], ascending=[False, True])['item_id'].tolist() == [
        'b',
        'a',
        'c',
        'd',
        'e',
    ]
    assert scripts.ndcg_at_k(
        frame.assign(score=scripts.cascade_rerank(frame['search_id'], s1, s2, k=5))
    ) == pytest.approx(1.0)
    with pytest.raises(ValueError, match='подряд'):
        scripts.group_sizes_in_order(pd.DataFrame({'search_id': ['a', 'b', 'a']}))
    blended = scripts.blend_predictions([s1, s2], frame['search_id'], weights=[0.5, 0.5], method='zscore')
    assert np.isfinite(blended).all()


def test_oof_scheme_enforces_no_leak_and_reuses_folds(tmp_path):
    rows = [
        {'search_id': f's{d}', 'item_id': f'i{i}', 'day': d, 'target': 3 if i == 0 else 0}
        for d in (0, 1, 2, 3, 4, 8, 9, 10, 11, 12)
        for i in range(4)
    ]
    pairs = pd.DataFrame(rows)
    calls = []

    def fake_fit(fit_df, score_df, _):
        assert not (set(fit_df['day']) & set(score_df['day']))
        calls.append((tuple(sorted(fit_df['day'].unique())), tuple(sorted(score_df['day'].unique()))))
        return np.zeros(len(score_df), dtype=np.float32)

    main = scripts.run_oof_scheme(pairs, 'main', fake_fit, tmp_path)
    fold_a = scripts.run_oof_scheme(pairs, 'fold_a', fake_fit, tmp_path)
    final = scripts.run_oof_scheme(pairs, 'final', fake_fit, tmp_path)
    assert len(calls) == 5 + 3 + 5  # fit_012->3 и fit_0123->4 переиспользованы без переобучения
    for scheme, df in [('main', main), ('fold_a', fold_a), ('final', final)]:
        scripts.check_scores(df, pairs, scheme)
    with pytest.raises(ValueError, match='подозрительный'):
        scripts.check_no_leak(pairs[pairs['day'] < 8].assign(ce_main=pairs.loc[pairs['day'] < 8, 'target']), 'ce_main')


def test_neural_losses_and_setrank_permutation_equivariance(tmp_path):
    t_targets = torch.tensor([0.0, 0.0, 3.0, 1.0])
    s_logits = torch.tensor([0.1, 0.2, 2.0, 0.5], requires_grad=True)
    t_logits = torch.tensor([1.5, -1.0, 3.0, 0.0])
    # Listwise не дает градиента на пассивной группе, а дистилляция — дает
    loss_click = scripts.listwise_softmax_loss(s_logits, t_targets, [2, 2])
    loss_click.backward()
    assert s_logits.grad[:2].abs().sum().item() == 0.0 and s_logits.grad[2:].abs().sum().item() > 0.0
    s_logits.grad.zero_()
    scripts.distillation_listwise_loss(s_logits, t_logits, t_targets, [2, 2]).backward()
    assert s_logits.grad[:2].abs().sum().item() > 0.0

    # SetRank обязан быть строго эквивариантен к перестановке строк внутри выдачи
    rng = np.random.default_rng(7)
    rows = [
        {
            'search_id': f's{s}',
            'item_id': f'i{i}',
            'category': s % 3,
            'pctr': float(rng.uniform(0.05, 0.4)),
            'f1': np.nan if (i == 4 and s % 2 == 0) else float(rng.normal()),
            'target': 3 if i == 0 else 0,
        }
        for s in range(25)
        for i in range(5)
    ]
    df = pd.DataFrame(rows)
    ckpt = tmp_path / 'setrank.pt'
    _, predict = scripts.fit_slate_transformer(
        df,
        ['pctr', 'f1', 'category'],
        cfg=scripts.SlateConfig(d_model=32, n_heads=2, n_layers=1, epochs=3, batch_searches=16),
        device='cpu',
        save_path=ckpt,
    )
    shuf = df.sample(frac=1.0, random_state=11).reset_index(drop=True)
    p1 = pd.Series(predict(df), index=pd.MultiIndex.from_frame(df[scripts.KEY])).sort_index()
    p2 = pd.Series(predict(shuf), index=pd.MultiIndex.from_frame(shuf[scripts.KEY])).sort_index()
    np.testing.assert_allclose(p1.to_numpy(), p2.to_numpy(), atol=1e-5)
    _, predict_loaded = scripts.load_slate_transformer(ckpt, device='cpu')
    np.testing.assert_allclose(predict(df), predict_loaded(df), atol=1e-6)
    assert scripts.path_size_mb(ckpt) > 0.0


def test_mlflow_tracking_roundtrip_and_portable_artifact_uri(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, 'TRACKING_DIR', tmp_path)
    monkeypatch.setattr(tracking, 'TRACKING_URI', f'sqlite:///{tmp_path / "mlflow.db"}')
    monkeypatch.setattr(tracking, 'ARTIFACT_DIR', tmp_path / 'artifacts')

    preds = pd.DataFrame({'search_id': ['b', 'a', 'a'], 'item_id': ['x', 'y', 'x'], 'score': [0.3, 0.1, 0.2]})
    assert tracking.predictions_sha256(preds) == tracking.predictions_sha256(preds.iloc[[2, 0, 1]])
    ps = pd.Series([0.5, 1.0], index=pd.Index(['007', 'a1'], name='search_id'))
    run_id = tracking.log_run(
        'H0',
        'rt',
        params={'features': ['pctr']},
        metrics={'ndcg_val': 0.75},
        per_search={'val': ps},
        predictions={'val': preds},
    )
    pd.testing.assert_series_equal(tracking.per_search_from_run(run_id, 'val'), ps.rename('ndcg'))

    # Симулируем перенос mlflow.db с чужого пути (macOS -> Linux) и проверяем автосинхронизацию URI
    with sqlite3.connect(tmp_path / 'mlflow.db') as conn:
        conn.execute(
            'UPDATE experiments SET artifact_location = ? WHERE name = ?',
            ('file:///nonexistent/old/artifacts', tracking.EXPERIMENT),
        )
    run_id2 = tracking.log_run(
        'H0',
        'after_move',
        params={'k': 1},
        metrics={'ndcg_val': 0.76},
        per_search={'val': ps},
        predictions={'val': preds},
    )
    assert len(tracking.export_runs_csv(tmp_path / 'runs.csv')) == 2 and run_id2 != run_id


def test_neural_folds_isolate_main_and_fold_a_schemes():
    rows = []
    for day in range(5):
        for s in range(4):
            sid = f'd{day}_s{s}'
            for i in range(3):
                rows.append(
                    {
                        'search_id': sid,
                        'item_id': f'i{i}',
                        'day': day,
                        'target': 1 if i == 0 else 0,
                        'pctr': 0.1 * (3 - i),
                        'user_history_present': 0.0,
                        'user_views_7d': 0.0,
                        'user_item_views_7d': 0.0,
                        'user_logcat_views_7d': 0.0,
                        'user_logcat_view_share_7d': np.nan,
                        'user_logcat_median_view_price_7d': np.nan,
                        'price_vs_user_logcat_median_7d': np.nan,
                        'user_item_hours_since_view': np.nan,
                        'user_logcat_hours_since_view': np.nan,
                    }
                )
    frame = pd.DataFrame(rows)
    # Разные значения в ce_main (+10) и ce_fold_a (-10) на днях 0..2: проверяем, что fold_a не видит ce_main
    scores = frame[scripts.KEY].assign(
        ce_main=np.where(frame['day'] <= 4, 10.0 + frame.index.to_numpy() * 0.01, np.nan),
        ce_fold_a=np.where(frame['day'] <= 3, -10.0 - frame.index.to_numpy() * 0.01, np.nan),
    )
    folds = scripts.make_neural_folds(frame, {'bge': scores})
    assert (folds.train['ce_bge'] > 0).all() and (folds.val['ce_bge'] > 0).all()
    assert (folds.fold_a_train['ce_bge'] < 0).all() and (folds.fold_a_val['ce_bge'] < 0).all()
    assert set(scripts.score_context_columns('bge')).issubset(folds.fold_a_train.columns)
    with pytest.raises(ValueError, match='пропуски'):
        scripts.attach_neural_scores(frame[frame['day'] == 4], {'bge': scores}, 'fold_a')


def test_e2e_ranker_reload_and_official_pack(tmp_path):
    # Сквозной прогон: обучение LightGBM -> сохранение -> повторная загрузка -> упаковка pack_submission -> сверка
    rng = np.random.default_rng(7)
    rows = [
        {
            'search_id': f's{s:02d}',
            'item_id': f'i{i:02d}',
            'category': s % 3,
            'pctr': float(0.8 - 0.05 * i if i == 0 else rng.uniform(0.05, 0.4)),
            'f1': float(rng.normal() + (2.0 if i == 0 else 0.0)),
            'target': 3 if i == 0 else (1 if i == 1 else 0),
        }
        for s in range(40)
        for i in range(12)
    ]
    df = pd.DataFrame(rows)
    save_p = tmp_path / 'lgb.txt'
    cols = ['pctr', 'f1', 'category']
    _, predict = scripts.fit_lightgbm_ranker(df, cols, n_estimators=20, min_child_samples=5, save_path=save_p)
    _, predict_loaded = scripts.load_lightgbm_ranker(save_p, cols)
    raw_scores = predict(df)
    np.testing.assert_allclose(raw_scores, predict_loaded(df), atol=1e-6)
    preds = df[scripts.KEY].assign(score=raw_scores)
    packed = scripts.build_submission(preds, df[scripts.KEY])
    assert save_p.exists() and scripts.path_size_mb(save_p) > 0.0
    assert scripts.ndcg_at_k(df.assign(score=raw_scores)) > 0.75
    assert packed.startswith(f'{scripts.load_official_packer().HEADER}\n')
