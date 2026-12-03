"""Test 08: auditoría reproducible de partición y referencia física."""
from pathlib import Path
import sys
import hashlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'datos_vigas_test08.csv'
OUT = ROOT / 'salidas'
FEATURES = ['L_m', 'b_m', 'h_m', 'E_Pa', 'P_N']
SEED = 7


def baseline_eb(X):
    """Magnitud de flecha en mm; voladizo con carga puntual en extremo."""
    I = X['b_m'] * X['h_m']**3 / 12
    return 1000 * X['P_N'] * X['L_m']**3 / (3 * X['E_Pa'] * I)


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    X, y, g = df[FEATURES], df['delta_mm'], df['beam_id']
    assert 'beam_id' not in FEATURES and 'delta_mm' not in FEATURES
    assert len(df) == 60 and g.nunique() == 12
    assert g.notna().all() and df.groupby('beam_id').size().eq(5).all()
    assert not df.duplicated(['beam_id', 'case_id']).any()
    assert np.isfinite(X.to_numpy()).all() and (X > 0).all().all()
    assert np.isfinite(y).all() and df['origen'].eq('sintetico_analitico_con_cortante').all()
    assert df.groupby('beam_id')[FEATURES[:4]].nunique().eq(1).all().all()

    # Reconstrucción del reparto defectuoso (sin usarlo para entrenar).
    old_tr, old_te = train_test_split(np.arange(len(df)), test_size=.2, random_state=SEED)
    old_overlap = set(g.iloc[old_tr]) & set(g.iloc[old_te])
    assert old_overlap, 'Se esperaba detectar mezcla en el código original'

    # Primero separar grupos; luego ajustar con train exclusivamente.
    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    tr, te = next(splitter.split(X, groups=g))
    gtr, gte = set(g.iloc[tr]), set(g.iloc[te])
    assert gtr.isdisjoint(gte), 'Fuga: vigas compartidas'
    assert gtr | gte == set(g) and len(tr) + len(te) == len(df)
    assert set(tr).isdisjoint(te)
    X_train, X_test = X.iloc[tr], X.iloc[te]
    y_train, y_test = y.iloc[tr], y.iloc[te]
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    assert scaler.n_samples_seen_ == len(tr)
    np.testing.assert_allclose(scaler.mean_, X_train.mean().to_numpy())
    np.testing.assert_allclose(scaler.var_, X_train.var(ddof=0).to_numpy())
    np.testing.assert_allclose(X_train_scaled.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(X_test_scaled, (X_test.to_numpy()-scaler.mean_)/scaler.scale_)
    # Validación cruzada ilustrativa exclusivamente en train: sin entrenar modelos.
    folds = []
    for k, (a, b) in enumerate(GroupKFold(n_splits=3).split(X_train, groups=g.iloc[tr]), 1):
        ga, gb = set(g.iloc[tr[a]]), set(g.iloc[tr[b]])
        assert ga.isdisjoint(gb) and (ga | gb).isdisjoint(gte)
        fold_scaler = StandardScaler().fit(X_train.iloc[a])
        np.testing.assert_allclose(fold_scaler.mean_, X_train.iloc[a].mean().to_numpy())
        assert fold_scaler.n_samples_seen_ == len(a)
        folds.append({'pliegue': k, 'vigas_train': ','.join(sorted(ga)), 'vigas_val': ','.join(sorted(gb)), 'filas_train':len(a), 'filas_val':len(b), 'solapamiento':len(ga & gb), 'muestras_escalador':int(fold_scaler.n_samples_seen_)})
    pd.DataFrame(folds).to_csv(OUT / 'validacion_grupos.csv', index=False)
    # Control independiente de etiquetas: no usa y ni ajusta parámetros.
    pred = baseline_eb(X_test)
    err = pred - y_test
    mae = float(err.abs().mean())
    partition = df[['beam_id','case_id']].copy()
    partition['particion'] = 'train'
    partition.loc[te, 'particion'] = 'test'
    partition.to_csv(OUT / 'particiones.csv', index=False)
    pd.DataFrame({'variable':FEATURES,'media_train':scaler.mean_, 'var_train':scaler.var_, 'escala_train':scaler.scale_, 'media_global_solo_auditoria':X.mean().to_numpy()}).to_csv(OUT / 'escalador.csv', index=False)
    result = df.iloc[te][['beam_id','case_id','delta_mm']].copy()
    result['delta_EB_mm'] = pred
    result['error_EB_mm'] = err
    result.to_csv(OUT / 'baseline_test.csv', index=False, float_format='%.9f')
    # Diagnóstico físico estratificado: sin elegir modelos ni umbrales con test.
    rmse = float(np.sqrt(np.mean(err**2)))
    by_beam = result.assign(abs_error_mm=err.abs(), sq_error_mm=err**2).groupby('beam_id').agg(
        n=('error_EB_mm','size'), MAE_mm=('abs_error_mm','mean'), mse_mm2=('sq_error_mm','mean'), max_abs_mm=('abs_error_mm','max'))
    by_beam['RMSE_mm'] = np.sqrt(by_beam.pop('mse_mm2'))
    by_beam.to_csv(OUT / 'error_por_viga.csv', float_format='%.9f')
    worst = result.loc[err.abs().idxmax()]
    lines = [
        f'Python {sys.version.split()[0]} | numpy {np.__version__} | pandas {pd.__version__} | scikit-learn {sklearn.__version__}',
        f'SHA256 CSV: {hashlib.sha256(DATA.read_bytes()).hexdigest()}',
        f'Datos: {len(df)} filas; {g.nunique()} vigas; 5 casos por viga; origen sintético.',
        f'Semilla: {SEED}; test_size: 0.2 (grupos en la corrección).',
        f'Original: train={len(old_tr)} filas; test={len(old_te)} filas; solapamiento={len(old_overlap)}: {", ".join(sorted(old_overlap))}',
        f'Corregido train: {len(tr)} filas, {len(gtr)} vigas: {", ".join(sorted(gtr))}',
        f'Corregido test: {len(te)} filas, {len(gte)} vigas: {", ".join(sorted(gte))}',
        f'Intersección: {sorted(gtr & gte)}; control de grupos: OK',
        f'Escalador: n_samples_seen_={scaler.n_samples_seen_}; media y varianza de train: OK; transform test: OK',
        f'Dimensiones X train/test: {X_train_scaled.shape} / {X_test_scaled.shape}; y: {y_train.shape} / {y_test.shape}',
        f'Baseline EB test: MAE={mae:.9f} mm; sesgo medio={err.mean():.9f} mm (EB - etiqueta).',
        f'Baseline EB test: RMSE={rmse:.9f} mm; máximo absoluto={abs(worst.error_EB_mm):.9f} mm ({worst.beam_id}/{worst.case_id}).',
        'Validación ilustrativa: GroupKFold(3) solo en train; disjunción y ajuste del escalador por pliegue: OK.',
        'No se entrenó una red ni se ejecutó ANSYS/MAPDL. MAE descriptivo, no certificación física.',
        'TODOS LOS CONTROLES PASARON.'
    ]
    log = '\n'.join(lines) + '\n'
    (OUT / 'control.txt').write_text(log, encoding='utf-8')
    print(log, end='')


if __name__ == '__main__':
    main()
