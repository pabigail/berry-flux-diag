"""Unit tests for noncollinear runs (VASP's vasp_ncl, with or without SOC).

A noncollinear run stores a two-component spinor per band, and each band
holds one electron. These use synthetic data; tests/test_febio3_ncl_vasp.py
runs real FeBiO3 runs.

The central check is an identity. A collinear spin-polarized state set,
rewritten as spinors - each up state as (psi_up, 0) and each down state as
(0, psi_down) - is the same occupied manifold, so its polarization must be
the collinear one. It must stay so after any rotation of the spin axis,
which mixes the two components of every band: the polarization does not
depend on the spin frame. Neither holds if the overlap does not sum over
both components, or if they are mapped onto the G grid together.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from pymatgen.io.vasp.outputs import Wavecar

from berry_flux_diag import Overlaps, VASPParser, paw, utils
from test_spin_polarized import parse_dicts, two_channels, with_new_coefficients
from test_wavecar_header import KPTS, write_wavecar

NBANDS = 3  # per spin channel in the parse_dicts helpers


# --- reading a noncollinear WAVECAR -----------------------------------------

def test_spinor_components_are_read_as_pymatgen_reads_them(tmp_path):
    f = tmp_path / "WAVECAR"
    write_wavecar(f, KPTS, nband=5, kind="ncl")
    wav, ref = paw.read_wavecar(f), Wavecar(str(f), vasp_type="ncl")
    assert wav["spinor"] and wav["nspin"] == 1 and len(wav["Cs"]) == 2
    for k in range(len(KPTS)):
        assert wav["Cs"][0][k].shape == wav["Cs"][1][k].shape == (5, len(wav["Gs"][k]))
        for b in range(5):
            np.testing.assert_array_equal(wav["Cs"][0][k][b], ref.coeffs[k][b][0])
            np.testing.assert_array_equal(wav["Cs"][1][k][b], ref.coeffs[k][b][1])
    assert not np.array_equal(wav["Cs"][0][0], wav["Cs"][1][0])


@pytest.mark.parametrize("spin", [1, 2])
def test_collinear_wavecars_are_not_spinors(tmp_path, spin):
    f = tmp_path / "WAVECAR"
    write_wavecar(f, KPTS, nband=4, spin=spin)
    wav = paw.read_wavecar(f)
    assert not wav["spinor"] and len(wav["Cs"]) == spin


def test_nbands_limits_both_components(tmp_path):
    f = tmp_path / "WAVECAR"
    write_wavecar(f, KPTS, nband=5, kind="ncl")
    wav = paw.read_wavecar(f, nbands=2)
    assert {c.shape[0] for comp in wav["Cs"] for c in comp} == {2}


def test_a_gamma_only_wavecar_is_still_rejected(tmp_path):
    f = tmp_path / "WAVECAR"
    write_wavecar(f, KPTS, nband=4, kind="gam")
    with pytest.raises(ValueError, match="gamma-only"):
        paw.read_wavecar(f)


def test_the_guard_accepts_noncollinear_only_when_asked():
    with pytest.raises(NotImplementedError, match="noncollinear"):
        utils.check_wavecar_type("ncl")
    utils.check_wavecar_type("ncl", allow_noncollinear=True)
    utils.check_wavecar_type("std", allow_noncollinear=True)
    with pytest.raises(NotImplementedError, match="gamma-only"):
        utils.check_wavecar_type("gam", allow_noncollinear=True)


# --- reconstruction -----------------------------------------------------------

def test_each_spinor_component_is_reconstructed_as_a_channel(monkeypatch):
    """get_paw_wfcn_data reconstructs component c with channel index c."""
    nk, nb, ng = 3, 2, 5

    class MM:
        def __init__(self, wf, encut):
            self.momentum_grid = np.zeros((ng, 3), dtype=int)

        def get_reciprocal_fullfw_kpoint(self, k, n, comp):
            return np.full((n, ng), 10 * k + comp, dtype=complex)

    wf = SimpleNamespace(spinor=True, nspin=1, nwk=nk, encut=100.0)
    monkeypatch.setattr(paw.Wavefunction, "from_files", classmethod(lambda cls, *a, **k: wf))
    monkeypatch.setattr(paw, "MomentumMatrix", MM)
    _, _, data = VASPParser.get_paw_wfcn_data("W", "P", "v", nb)
    assert data.shape == (nb, nk, 2, ng)
    for k in range(nk):
        for comp in range(2):
            assert np.all(data[:, k, comp, :] == 10 * k + comp)
    with pytest.raises(ValueError, match="noncollinear"):
        VASPParser.get_paw_wfcn_data("W", "P", "v", (nb, nb))

    kpts = [np.array([0, 0, i / nk]) for i in range(nk)]
    monkeypatch.setattr(VASPParser, "get_paw_wfcn_data",
                        lambda *a, **k: (np.zeros((ng, 3)), ng, data))
    d = VASPParser.paw_wfcn_dict("W", "P", "v", nb, kpts)
    for i, k in enumerate(kpts):
        np.testing.assert_array_equal(d[tuple(k)]["wfcn"], data[:, i])


# --- the overlaps -------------------------------------------------------------

def spinor_parse(collinear, rotation=None):
    """The noncollinear parse dict holding a collinear one's states as
    spinors: up states (psi, 0), then down states (0, psi), optionally all
    rotated by one 2x2 unitary acting on the spinor components."""
    out = {k: v for k, v in collinear.items()
           if not k.startswith(("pol_band_fill", "np_band_fill"))}
    out.update(spin_pol=False, noncollinear=True,
               pol_band_fill=2 * NBANDS, np_band_fill=2 * NBANDS)
    for d in ("pol_wfcn_dict", "np_wfcn_dict"):
        new = {}
        for k, v in collinear[d].items():
            up, down = v["wfcn"]
            spinors = np.zeros((2 * NBANDS, 2, up.shape[1]), dtype=complex)
            spinors[:NBANDS, 0], spinors[NBANDS:, 1] = up, down
            if rotation is not None:
                spinors = np.einsum("ij,bjg->big", rotation, spinors)
            new[k] = {"wfcn": spinors, "gvecs": v["gvecs"]}
        out[d] = new
    return out


def overlaps(parse):
    return Overlaps.Overlaps(parse, eig_thresh=10.0, sing_val_thresh=0.0)


def electronic(parse):
    return np.array(overlaps(parse).electronic_change()[0])


@pytest.fixture(scope="module")
def collinear():
    up, _ = parse_dicts()
    return two_channels(up, with_new_coefficients(up, seed=1))


def su2(theta, phi, chi):
    return np.array([[np.exp(1j * phi) * np.cos(theta), np.exp(1j * chi) * np.sin(theta)],
                     [-np.exp(-1j * chi) * np.sin(theta), np.exp(-1j * phi) * np.cos(theta)]])


def test_the_random_states_exercise_the_g_vector_mapping(collinear):
    """Otherwise the per-component mapping below would go untested."""
    d = collinear["pol_wfcn_dict"]
    gvecs = [v["gvecs"] for v in d.values()]
    assert any(not utils.check_gvecs_same(gvecs[0], g) for g in gvecs[1:])


def test_collinear_states_as_spinors_give_the_collinear_polarization(collinear):
    np.testing.assert_allclose(electronic(spinor_parse(collinear)), electronic(collinear),
                               rtol=0, atol=1e-10)


@pytest.mark.parametrize("angles", [(0.3, 0.0, 0.0), (0.7, 0.4, -1.1), (np.pi / 2, 0.2, 0.9)])
def test_rotating_the_spin_axis_does_not_change_the_polarization(collinear, angles):
    rotated = spinor_parse(collinear, su2(*angles))
    # The rotation really mixes the components of each band.
    first = next(iter(rotated["pol_wfcn_dict"].values()))["wfcn"]
    assert np.abs(first[:NBANDS, 1]).max() > 0.1
    np.testing.assert_allclose(electronic(rotated), electronic(collinear), rtol=0, atol=1e-10)


def test_one_spinor_component_alone_is_not_the_answer(collinear):
    """Guards the sum over components: dropping the down component changes
    the result, so the tests above would catch an overlap that ignored it."""
    rotated = spinor_parse(collinear, su2(0.7, 0.4, -1.1))
    truncated = {**rotated}
    for d in ("pol_wfcn_dict", "np_wfcn_dict"):
        truncated[d] = {k: {"wfcn": np.stack([v["wfcn"][:, 0], 0 * v["wfcn"][:, 1]], axis=1),
                            "gvecs": v["gvecs"]} for k, v in rotated[d].items()}
    assert not np.allclose(electronic(truncated), electronic(collinear), atol=1e-6)


def test_each_spinor_band_holds_one_electron(collinear):
    """The same spinors with weight 2 per band would double the result: the
    weight is 1, so the electronic change is the plain sum over strings."""
    parse = spinor_parse(collinear)
    sums, lens, _ = overlaps(parse).compute_string_sums()
    np.testing.assert_allclose(electronic(parse), np.array(sums) / np.array(lens),
                               rtol=0, atol=1e-12)


def test_a_run_cannot_be_both_spin_polarized_and_noncollinear(collinear):
    with pytest.raises(ValueError, match="both"):
        overlaps({**collinear, "noncollinear": True})


def test_a_chain_must_not_mix_noncollinear_and_collinear_pairs(collinear):
    nospin, _ = parse_dicts()
    ncl = spinor_parse(collinear)
    with pytest.raises(ValueError, match="noncollinear"):
        Overlaps.chain_polarization([{**nospin}, ncl], eig_thresh=10.0, sing_val_thresh=0.0)
