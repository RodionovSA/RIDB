import sys
import warnings

import numpy as np
import pytest

from ridb import RIDB, convert_spectral

DB = RIDB()
MODELS = [(name, model) for name in DB.materials for model in DB.get_material(name).models]


def table_nm(mat):
    """Raw data as (wavelength in nm, n + ik)."""
    x, n, k = mat.rawdata.astype(float).T
    return convert_spectral(x, mat._base_units(), 'nm'), n + 1j * k


# ---- n, k table ----
@pytest.mark.parametrize('name', DB.materials)
def test_n_does_not_depend_on_order_or_units(name):
    mat = DB.get_material(name)
    wvl, N = table_nm(mat)
    np.testing.assert_allclose(mat.n(wvl), N, atol=1e-5)
    np.testing.assert_allclose(mat.n(wvl[::-1]), N[::-1], atol=1e-5)
    np.testing.assert_allclose(mat.n(float(wvl[5])), N[5:6], atol=1e-5)
    np.testing.assert_allclose(mat.n(convert_spectral(wvl, 'nm', 'eV'), 'eV'), N, atol=1e-5)


def test_n_warns_outside_range():
    with pytest.warns(UserWarning, match='outside the measured range'):
        DB.get_material('Ag_Rakic').n(50)


# ---- Lorentzian fits ----
@pytest.mark.parametrize('name', DB.materials)
def test_lorentz_fit_is_close_to_table(name):
    mat = DB.get_material(name)
    wvl, N = table_nm(mat)
    lo, hi = mat.metadata['data']['lorentz_params']['range']
    inside = (wvl >= lo) & (wvl <= hi)
    assert abs(mat.n_lorentz(wvl[inside]) - N[inside]).mean() < 0.1


# ---- dispertorch ----
def test_measured_films_have_models():
    assert len(MODELS) == 12
    assert DB.get_material('Ag_Rakic').models == []


@pytest.mark.parametrize('name, model', MODELS)
def test_model_matches_table_within_stated_error(name, model):
    pytest.importorskip('dispertorch')
    import torch
    mat = DB.get_material(name)
    entry = mat.metadata['data']['models'][model]
    wvl, N = table_nm(mat)
    lo, hi = entry['range']
    inside = (wvl > lo - 0.5) & (wvl < hi + 0.5)
    assert inside.sum() > 50
    n, k = mat.to_dispertorch(model, dtype=torch.float64).nk(torch.tensor(wvl[inside]))
    assert abs(n.numpy() + 1j * k.numpy() - N[inside]).max() <= entry['max_error']


@pytest.mark.parametrize('name', DB.materials)
def test_lorentz_export_matches_epsilon_lorentz(name):
    pytest.importorskip('dispertorch')
    import torch
    mat = DB.get_material(name)
    wvl = np.linspace(*mat.metadata['data']['lorentz_params']['range'], 50)
    eps = mat.to_dispertorch('lorentz', dtype=torch.float64).permittivity(torch.tensor(wvl))
    np.testing.assert_allclose(eps.numpy(), mat.epsilon_lorentz(wvl), rtol=1e-7)  # hc is rounded in dispertorch


@pytest.mark.parametrize('name', DB.materials)
def test_tabulated_export_is_the_table(name):
    pytest.importorskip('dispertorch')
    import torch
    mat = DB.get_material(name)
    wvl, N = table_nm(mat)
    # float32 (default) and float64 models, at the table points
    for dtype, atol in ((None, 1e-5), (torch.float64, 1e-9)):
        n, k = mat.to_dispertorch('tabulated', dtype=dtype).nk(torch.tensor(wvl))
        np.testing.assert_allclose(n.numpy() + 1j * k.numpy(), N, atol=atol)
    # nominal (rounded) edges are inside the table, and between points it agrees with n()
    fine = np.linspace(round(wvl.min()), round(wvl.max()), 500)
    n, k = mat.to_dispertorch('tabulated', dtype=torch.float64).nk(torch.tensor(fine))
    np.testing.assert_allclose(n.numpy() + 1j * k.numpy(), mat.n(fine), atol=5e-3)


def test_tabulated_raises_outside_table():
    pytest.importorskip('dispertorch')
    import torch
    with pytest.raises(ValueError, match='outside the table range'):
        DB.get_material('Ag_Rakic').to_dispertorch('tabulated').n(torch.tensor([100.0]))


def test_default_model_and_fallback():
    dt = pytest.importorskip('dispertorch')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert isinstance(DB.get_material('Si3N4_LPCVD_120226').to_dispertorch(), dt.ForouhiBloomer)
        DB.get_material('Ag_Rakic').to_dispertorch('lorentz')
    with pytest.warns(UserWarning, match='no stored dispersion model'):
        DB.get_material('Ag_Rakic').to_dispertorch()


def test_unknown_model_raises():
    with pytest.raises(ValueError, match='forouhi_bloomer'):
        DB.get_material('Si3N4_LPCVD_120226').to_dispertorch('nope')


def test_missing_dispertorch_message(monkeypatch):
    monkeypatch.setitem(sys.modules, 'dispertorch', None)
    with pytest.raises(ImportError, match='0.2.1'):
        DB.get_material('Si3N4_LPCVD_120226').to_dispertorch()
