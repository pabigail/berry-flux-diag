"""G-type AFM FeBiO3 in VASP, noncollinear, without and with spin-orbit coupling.

The runs are in febio3_spin_ibz_runs/VASP_NCL (see its README), made with
make_inputs.py there from the collinear full-BZ runs in ../VASP_AFM: the
same POSCAR, POTCAR, KPOINTS and INCAR, with only the spin treatment
changed (LNONCOLLINEAR, SAXIS = 0 0 1, NBANDS = 96, vasp_ncl). The Fe
moments are +-5 muB along a - b (Cartesian y), so every spinor has both
components. Four cases, each a pol / np pair on the full 5x5x5 mesh:

    u0_ncl    U = 0,      no SOC       u0_soc    U = 0,      LSORBIT
    u5p3_ncl  U = 5.3 eV, no SOC       u5p3_soc  U = 5.3 eV, LSORBIT

Point at the folder (the WAVECARs are too large to commit, and the POTCAR
cannot be redistributed):

    export BFD_FEBIO3_NCL_VASP=/path/to/febio3_spin_ibz_runs/VASP_NCL

Measured when this was written, against the collinear runs
(tests/test_febio3_afm_vasp.py):

- The *_ncl runs' occupied manifolds are the collinear ones turned into
  spinors along +-y, to 1 - s_min <= 4e-7 at every k-point. With the spin
  directions swapped the same comparison gives 0.998.
- The collinear states turned into spinors and sent through the
  noncollinear code path give the collinear polarization to 1e-13.
- Even so, the *_ncl polarizations are 0.038 (U = 0) and 0.021 (U = 5.3 eV)
  uC/cm^2 above the collinear ones, and their energies 0.3-0.9 meV below.
  That difference is between the two DFT runs, not in this code: VASP's
  noncollinear runs converge to very slightly different states (plausibly
  from how the GGA is evaluated in noncollinear mode; not verified).
- SOC raises the polarization by 0.954 (U = 0) and 0.953 (U = 5.3 eV)
  uC/cm^2.

Each case is parsed once per module and only scalars are kept. With the
data present this file takes about 8 minutes.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import pytest

import berry_flux_diag as bfd

RUNS_ENV = "BFD_FEBIO3_NCL_VASP"
CASES = ["u0_ncl", "u5p3_ncl", "u0_soc", "u5p3_soc"]
OCCUPIED = 78                 # 78 valence electrons, one per spinor band

# Polarizations (uC/cm^2) from the runs made 2026-12-10 (VASP 6.4.2).
PINNED = {
    "u0_ncl": 95.61504191814029,
    "u5p3_ncl": 93.089657826712,
    "u0_soc": 96.56929805089182,
    "u5p3_soc": 94.04287516782614,
}
PINNED_ATOL = 1e-6

# The collinear full-BZ polarizations, pinned in test_febio3_afm_vasp.py.
COLLINEAR = {"u0": 95.57746933621665, "u5p3": 93.06893841387966}
# How far the *_ncl runs may sit from them: the measured differences are
# 0.038 and 0.021 uC/cm^2, from the DFT (see above).
NCL_VS_COLLINEAR_ATOL = 0.06


@pytest.fixture(scope="module")
def runs() -> Path:
    path = os.environ.get(RUNS_ENV)
    if not path:
        pytest.skip(f"set {RUNS_ENV} to the febio3_spin_ibz_runs/VASP_NCL folder to run these")
    path = Path(path)
    if not (path / "u0_ncl" / "pol" / "WAVECAR").is_file():
        pytest.skip(f"{path} has no u0_ncl/pol/WAVECAR")
    return path


@pytest.fixture(scope="module")
def results(runs):
    out = {}

    def get(case):
        if case not in out:
            p, n = runs / case / "pol", runs / case / "np"
            d = bfd.VASPParser.vasp_parser(p / "POSCAR", n / "POSCAR", p / "WAVECAR",
                                           n / "WAVECAR", p / "POTCAR", p, n)
            pol = float(bfd.Overlaps.Overlaps(d).compute_polarization()[0])
            out[case] = {"noncollinear": d["noncollinear"], "spin_pol": d["spin_pol"],
                         "bands": (d["pol_band_fill"], d["np_band_fill"]),
                         "nk": len(d["kpoint_list"]), "polarization": pol}
            del d
            gc.collect()
        return out[case]
    return get


@pytest.mark.parametrize("case", CASES)
def test_the_runs_are_read_as_noncollinear(results, case):
    r = results(case)
    assert r["noncollinear"] is True and r["spin_pol"] is False
    assert r["bands"] == (OCCUPIED, OCCUPIED)
    assert r["nk"] == 125


@pytest.mark.parametrize("case", CASES)
def test_pinned(results, case):
    np.testing.assert_allclose(results(case)["polarization"], PINNED[case],
                               rtol=0, atol=PINNED_ATOL)


@pytest.mark.parametrize("u", ["u0", "u5p3"])
def test_without_soc_the_collinear_polarization_is_reproduced(results, u):
    assert abs(results(f"{u}_ncl")["polarization"] - COLLINEAR[u]) < NCL_VS_COLLINEAR_ATOL


@pytest.mark.parametrize("u", ["u0", "u5p3"])
def test_soc_raises_the_polarization_by_about_one_percent(results, u):
    shift = results(f"{u}_soc")["polarization"] - results(f"{u}_ncl")["polarization"]
    assert 0.9 < shift < 1.0
