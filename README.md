# berry-flux-diag

**berry-flux-diag** is a DFT pre- and post-processing package to compute **differences in formal polarization** using the **Berry Flux diagonalization** approach. For details on the methodology, see:

- [Bonini et al., *Phys. Rev. B* 102, 045141 (2020)](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.102.045141)  
- [Poteshman et al., *npj Comp. Mat.* 12(1), (2026) ](https://www.nature.com/articles/s41524-025-01955-1)

**berry-flux-diag** supports multiple DFT codes, including **Quantum ESPRESSO** and **VASP**, via optional dependency groups.

---

## What's new

This release fixes several bugs that produced a plausible but wrong
polarization rather than an error. It removes the Intel MKL dependency
by reimplementing the part of `pawpyseed` that was used, makes the VASP
path roughly 15× faster, adds collinear spin-polarized calculations for
both codes, accepts DFT runs on the irreducible Brillouin zone, reads
noncollinear and spin-orbit VASP runs, and adds more robust and systematic
testing.

These changes were implemented with [Claude Code](https://claude.com/claude-code).
All tests and features were manually reviewed.

### 1. Bug fixes

Several of these changed a polarization without raising an error, so
**results from earlier versions may be affected**, as noted per item.

- **Occupied-band count.** The number of bands in the Berry flux was read
  from the occupations: a band counted where its occupation was above
  10⁻⁶, and k-points were combined with an off-by-one. With smearing, the
  lowest conduction band of a small-gap insulator passes that threshold
  near the band edges, so it could be included, depending on the k-point
  order. An included band counts as fully occupied, however small its
  occupation. The count is now the electron count (`NELECT` / 2 in VASP,
  `nelec` / 2 in QE). A run with no gap between the occupied and empty
  bands raises an error, and large smearing tails give a warning.
  Materials with uniform filling across k-points, such as BaTiO₃, are
  unaffected, but small-gap systems run with smearing may be.
- **Duplicate k-point strings.** `get_strings` grouped k-points by exact
  float equality but filled the groups with a 1e-5 tolerance. When the two
  disagreed, a string was counted twice and the polarization averaged over
  an inflated string count. Regular meshes, including BaTiO₃, are unchanged.
- **QE valence charges.** `Zval` was read at a fixed line offset in the QE
  output, which differs between QE builds. When the offset missed, the
  previous species' charge was silently reused, giving a wrong ionic term.
  Charges are now paired to species by position and checked.
- **PAW momentum-grid cutoff.** The grid VASP wavefunctions are expressed
  on was pinned at 1000 eV. It now defaults to 4 × ENCUT, the size the
  matrix elements actually need, and a convergence check backs it (see
  [PAW reconstruction](https://github.com/pabigail/berry-flux-diag#paw-reconstruction-for-vasp)). BaTiO₃ moves from
  45.84 to 45.79 µC/cm².
- **Physical constants.** The exact SI value of the elementary charge is
  now pinned, alongside the untruncated Bohr radius. Previous versions used
  different levels of precision at different points of the calculation.
- **Stated constraints are now enforced.** Each of these used to give a
  plausible number instead of an error:
  - the two runs having different k-point meshes or k-point order;
  - the two structures listing atoms in different orders;
  - a symmetry-reduced (irreducible-wedge) k-point set, which was read as
    if it were the full mesh. Such runs are now unfolded to the full mesh
    instead (see [IBZ runs](https://github.com/pabigail/berry-flux-diag#6-dft-runs-on-the-irreducible-brillouin-zone)).
- **Unsupported calculations are rejected, not misread.** These now raise
  an error that says what to change:
  - QE noncollinear and spin-orbit runs;
  - Γ-only WAVECARs;
  - noncollinear WAVECARs on an IBZ k-point set (on the full mesh they
    are now supported; see [Supported calculations](https://github.com/pabigail/berry-flux-diag#supported-calculations));
  - VASP 6 double-precision WAVECARs, which `pawpyseed` read silently as
    single precision.
- **Preprocessing.** The number of interpolated images was decided from the
  displacement *before* translation, so it asked for more SCF runs than
  needed (six structures instead of two in one test case).
- **jobflow layer** (`BFDMaker`, `BFDJobs`). This code could not have run:
  - it called a function that does not exist;
  - it imported modules by names that do not exist;
  - a `psuedos`/`pseudos` misspelling made a parsed QE input fail to write
    back out.

  These are fixed, and the preprocessing logic now lives in one tested
  place. BFDJobs and BFDMaker import with current atomate2 (0.1.7), but
  they handle non-spin-polarized, full-BZ runs only and have no end-to-end
  test; these fixes are covered by checks on their source.
- **Diagnostics.** The `eig_thresh` setting was stored but never read. Both
  convergence thresholds are now named, explained, and adjustable.
- **Packaging.** `pyproject.toml` had no build system, every install command
  in this README failed under zsh, and `pip install .` did not install the
  `all` extra. These are fixed, and the package is licensed BSD-3-Clause.

**Breaking changes:**
- `preprocess_structs` and `preprocess_POSCARS` take `max_disp`, not
  `MAX_DISP`.
- `VASPParser.get_wfcn_data_from_vasp_pawpy` and `wfcn_dict_from_pawpy` are
  renamed `get_paw_wfcn_data` and `paw_wfcn_dict`. `vasp_parser`'s
  signature is unchanged.
- Progress and results are logged rather than printed (see
  [Logging](https://github.com/pabigail/berry-flux-diag#logging)).
- `VASPParser_unnormalized` is removed. It skipped the PAW reconstruction,
  so its polarization was not physically correct (5.9% off in the BaTiO₃
  electronic term). It was kept only because it was the one VASP path that
  ran without the MKL, and `VASPParser` now does too.

### 2. Dependency removal: `pawpyseed` and the Intel MKL

VASP wavefunctions need a PAW reconstruction step, which used to come from
[`pawpyseed`](https://github.com/kylebystrom/pawpyseed). Its C core needs
the Intel MKL, so the VASP path could not run on a Mac, and the package has
not been released since 2021.

`berry_flux_diag.paw` is a NumPy reimplementation of exactly the part of
`pawpyseed` that was used, and nothing else. The VASP extra no longer
installs anything beyond the base dependencies. The reimplementation was
checked against `pawpyseed`'s own C code, and every coefficient agrees to
1.5 × 10⁻¹⁴ relative. Details and attribution are in
[PAW reconstruction](https://github.com/pabigail/berry-flux-diag#paw-reconstruction-for-vasp).

### 3. Optimizations

Measured on the BaTiO₃ test case (6×6×6 mesh, 20 occupied bands,
4 × ENCUT grid, M3 Max):

| Stage | Before | After |
|---|---|---|
| PAW reconstruction, per WAVECAR, at the old 1000 eV grid | ~115 s (`pawpyseed`) | ~6 s (first NumPy version) |
| `vasp_parser` (both runs) | 30.3 s (first NumPy version) | **9.3 s** |
| Overlaps and Berry phases (`compute_string_sums`) | 281 s | **11 s** |
| BaTiO₃ VASP regression test | ~8 min | **32 s** |

How:
- **Overlaps.** Each overlap matrix is one matrix product instead of a
  double loop, the plane-wave remapping is vectorized, and an overlap
  matrix that recurs across strings is computed once per call.
- **Parsing.**
  - The WAVECAR headers are read once instead of re-reading each whole file
    with pymatgen.
  - The angular and radial factors of the PAW sum are built once per
    k-point rather than per band and per site.
  - The polar and non-polar runs are reconstructed in parallel threads.
- **String sums.** These used to be re-summed once per string (quadratic in
  the number of strings).

Every optimization step was required to leave the output **bit-identical**
to the previous step, not merely within tolerance.

### 4. Testing

The previous single test file had never run; it failed to import. There
are now **457 tests in 29 files**. Only the VASP regression test, the
spin-polarized and IBZ BaTiO₃ tests, the FeBiO₃ AFM and noncollinear
tests and the LiNbO₃ chain tests need data that is not in the repository.
Coverage includes:
- **Regression fixtures** for BaTiO₃ (QE and VASP), compared with
  `rtol=0`. The default relative tolerance had let a
  constant change pass unnoticed.
- **The PAW building blocks against closed forms:**
  - the spherical Bessel transform of a Gaussian;
  - Y_lm orthonormality;
  - spline accuracy;
  - the G sphere against brute force.
- **A synthetic WAVECAR writer.** The new header reader is checked against
  pymatgen on every WAVECAR layout, including the ones that are then
  rejected.
- **Tests for the bug fixes above**, covering the inputs the old code got
  wrong. Examples are a smeared conduction band that passes the old
  occupation threshold at a few k-points, a QE banner
  layout without the MD5 line, and k-points off a line by 1e-7.
- **Optimizations against the code they replaced.** Each optimization is
  tested against the replaced code, kept verbatim in its test, at the bit
  level. For the later steps the tests were also *mutation-checked*: the
  new code was deliberately broken in several ways to confirm a test
  fails.
- **IBZ unfolding against exact states.** Bloch sums of Gaussians have
  plane-wave coefficients known at every k, so their unfolded IBZ states
  are checked exactly, on structures with nonzero fractional translations
  (BaTiO₃ shifted off its symmetry origin, and hcp Zn with its screw
  axis). The same test fails when the translation phase is dropped.

See [Testing](https://github.com/pabigail/berry-flux-diag#testing) for how to run them.

### 5. Collinear spin-polarized calculations

Spin-polarized runs (VASP `ISPIN = 2`, QE `nspin = 2`) now work for both
codes. Nothing needs to be set: whether a run is spin-polarized is read
from the WAVECAR header or the QE XML, and the polar and non-polar runs
must agree. Each spin channel's Berry phases are computed separately with
its own band count, and the two channels are added.

- **VASP:** the PAW reconstruction now handles both channels. The
  augmentation term depends only on k and G, so it is built once per
  k-point and shared by the two channels.
- **QE:** the spin-polarized reader had never worked. Its two channels were
  stored as a NumPy object array, which `np.linalg.svd` refuses.

BaTiO₃ is non-magnetic, so a spin-polarized run of it should reproduce the
non-spin polarization. It does, in both codes:
- **Exactly** when the same states are used as both channels.
- **To within 10⁻³ µC/cm²** across separate DFT runs, which converge to
  very slightly different states.

| | non-spin | spin-polarized | difference |
|---|---|---|---|
| QE (µC/cm²) | 45.50666 | 45.50574 | 9 × 10⁻⁴ |
| VASP (µC/cm²) | 45.78751 | 45.78727 | 2.4 × 10⁻⁴ |

### 6. DFT runs on the irreducible Brillouin zone

The DFT calculations can now be run on the irreducible Brillouin zone
(IBZ) alone, which makes them faster: BaTiO₃ needs 18 k-points instead of
216 (VASP, 6×6×6) or 125 (QE, 5×5×5). Berry flux diagonalization itself
still needs the wavefunctions on the **full Brillouin zone**, since its
Wilson loops run along strings of k-points across the whole zone. So the
parsers unfold the IBZ states to the full mesh before computing anything.
Nothing needs to be set: a k-point list that is not a full mesh is taken
as an IBZ.

**The symmetry phase.** Each point k′ of the full mesh is the image of an
IBZ point k under a symmetry operation {W|t} (rotation W, fractional
translation t): k′ = Rk with R = W⁻ᵀ, or −Rk when time reversal is used
as well. The state at k′ is the IBZ state with each plane-wave coefficient
moved from G to RG and multiplied by a phase:

```
c_k′(RG) = exp(−2πi R(k+G)·t) c_k(G)        (complex-conjugated under time reversal)
```

This phase is essential for correctness. Its factor exp(−2πi RG·t)
changes from one plane wave to the next, so it changes the state itself,
not just its gauge, and the gauge invariance of Berry flux
diagonalization does not absorb it. Leaving it out gives wrong states,
and a wrong polarization, for any operation with a fractional translation
(a screw axis, a glide plane, or a structure not centred on its symmetry
origin). Only the remaining factor exp(−2πi Rk·t), the same for every G,
is a global phase per k-point, which cancels. A rotation the two
structures share can have a different t in each, so each run is unfolded
with its own translations.

**Both runs must use the same k-points.** The polar and non-polar runs
must still use one identical k-point list, as on the full mesh. That list
must be reduced with only the symmetry operations both structures share,
together with time reversal. For BaTiO₃ that is the 8 operations of P4mm,
not the 48 of cubic Pm-3m. Each code's own automatic reduction would give
each structure a different list, so the IBZ is run in two steps:

1. **SCF** with symmetry on, as usual, on the full mesh.
2. **NSCF** on the shared IBZ list, with symmetry off so that the code
   keeps the list as given:
   - **VASP:** `ICHARG = 11`, `ISYM = 0`, `LWAVE = .TRUE.`, and an explicit
     `KPOINTS` file.
   - **Quantum ESPRESSO:** `calculation = 'nscf'`, `nosym = .true.` and
     `noinv = .true.`, with a `K_POINTS crystal` card.

`berry_flux_diag.symmetry` computes the shared list and writes it for
either code:

```python
from pymatgen.core import Structure
from berry_flux_diag import symmetry

pol = Structure.from_file("pol/POSCAR")
non_pol = Structure.from_file("np/POSCAR")
shared = symmetry.shared_symmetry(pol, non_pol)  # add magmoms for spin-polarized runs
mesh = symmetry.monkhorst_pack((6, 6, 6), shift=(1, 1, 1))  # the full-BZ mesh
reps, mult = symmetry.reduce_mesh(mesh, shared.k_rotations)

kpoints = symmetry.vasp_kpoints_text(mesh[reps], mult)  # VASP KPOINTS file
card = symmetry.qe_kpoints_text(mesh[reps], mult)       # QE K_POINTS card
```

For a spin-polarized run, give `shared_symmetry` each structure's
collinear moments. Only operations that map every atom onto an atom with
the same moment are used: one that exchanged up and down moments would map
each spin channel onto the other. When the IBZ runs are parsed, an error
is raised if their list was not reduced with the shared operations, if
their k-point weights do not match the multiplicities, or if it does not
unfold to a full mesh.

On BaTiO₃ the IBZ runs reproduce the full-BZ runs in both codes:

| | non-spin, full BZ | non-spin, IBZ | spin, full BZ | spin, IBZ |
|---|---|---|---|---|
| QE (µC/cm²) | 45.50666 | 45.50895 | 45.50574 | 45.50774 |
| VASP (µC/cm²) | 45.78751 | 45.78986 | 45.78727 | 45.78895 |

- **Unfolding is exact:** a full-BZ run's own IBZ states, unfolded,
  reproduce its states at every other mesh point to the DFT convergence.
  1 − the smallest singular value of their overlap is 5 × 10⁻⁹ (QE) and
  10⁻⁶ (VASP).
- **The remaining 2 × 10⁻³ µC/cm²** comes from the DFT. The SCF + NSCF
  runs converge to very slightly different states than the full-BZ runs,
  and these small differences add up coherently over the mesh. Tighter
  DFT convergence would reduce it.
- **Faster parsing too:** only the IBZ k-points are read and
  PAW-reconstructed. For BaTiO₃ VASP, parsing takes about 4 s instead of
  9.4 s.

---

## Workflow Overview

To compute differences in formal polarization:

1. **Pre-process your input DFT files**  
   - **VASP**: `INCAR`, `POSCAR`, `KPOINTS`  
   - **Quantum ESPRESSO**: `qe.in`  
   - See tutorials/preprocess\_DFT.ipynb

2. **Run the DFT calculation**

3. **Post-process the DFT output** to compute differences in formal polarization
   -  (See tutorials/postprocess\_DFT.ipynb)
   - If step 1 interpolated images between the two structures, parse each
     adjacent pair (pol → image 1, image 1 → image 2, …, image n → np),
     each with its first structure as the polar one. Pass the pairs to
     `Overlaps.chain_polarization`, which works for both codes, with or
     without spin, on the full BZ or the IBZ. As in BFDJobs, it sums only
     the electronic parts over the pairs, and computes the ionic part once,
     from the two ends:

     ```python
     from berry_flux_diag.Overlaps import chain_polarization
     dirs = ["pol_orig", "interp_1", "np_trans"]
     pairs = (bfd.VASPParser.vasp_parser(f"{a}/POSCAR", f"{b}/POSCAR", f"{a}/WAVECAR",
                                         f"{b}/WAVECAR", f"{a}/POTCAR", a, b)
              for a, b in zip(dirs[:-1], dirs[1:]))     # a generator: one pair in memory at a time
     result = chain_polarization(pairs)
     result["polarization_norm"], result["polarization_cartesian"]
     ```

Unlike the standard approach—where formal polarization is computed separately for two reference structures and then subtracted along the same branch—**Berry Flux diagonalization computes a gauge-invariant difference directly from the wavefunctions of both structures together**.

---

## Constraints

The first three are checked when the output is parsed, and a violation
raises an error naming what to change.

- Both reference structures must have **the same number of atoms in the same order** in the input files.  
- The DFT calculations for the two structures must use **the same k-points**: the same full mesh, or the same IBZ list.
- Wavefunctions must be saved either over the entire BZ, or on the IBZ shared by the two structures:
    - Full BZ:
        - VASP: `INCAR` must have `LWAVE = True` and `ISYM = -1`
        - Quantum ESPRESSO: .in file must have `nosym = True` in `&SYSTEM` and `wf_collect = True` in `&CONTROL`
    - IBZ: an SCF followed by an NSCF on the shared IBZ list (see [IBZ runs](https://github.com/pabigail/berry-flux-diag#6-dft-runs-on-the-irreducible-brillouin-zone))
- Apply translation that minimizes maximum atomic displacement between two reference structures; if the translation that minimizes this distance is still > 0.3 Angstroms, add as many interpolations as necessary so that the max atomic displacement between any two adjacent structures is <= 0.3 Angstroms. See the preprocessing tutorial for automated code to do so, and [Poteshman et al., *npj Comp. Mat.* 12(1), (2026) ](https://www.nature.com/articles/s41524-025-01955-1) for more details. 

### Supported calculations

| | Quantum ESPRESSO | VASP |
|---|---|---|
| Non-spin-polarized | ✅ | ✅ |
| Collinear spin-polarized | ✅ | ✅ |
| Full-BZ k-points | ✅ | ✅ |
| IBZ k-points (unfolded to the full BZ) | ✅ | ✅ |
| Noncollinear / spin-orbit, full BZ | ❌ | ✅ |
| Noncollinear / spin-orbit, IBZ | ❌ | ❌ |
| Γ-only | — | ❌ |

Spin polarization, noncollinear runs and IBZ runs are detected
automatically. A noncollinear VASP run (`vasp_ncl`, with or without
`LSORBIT`) is read as one manifold of two-component spinors, one electron
per band; it must be on the full mesh (`ISYM = -1`), because unfolding
spinors from the IBZ is not implemented. Noncollinear QE runs and Γ-only
runs raise an error.

---

## Logging

The package logs rather than prints, so importing it stays quiet and it
will not interfere with the logging of a program that uses it. Warnings —
an underconverged k-mesh, a band filling that differs between the two runs
— appear by default. Progress and results do not, until you ask:

```python
import berry_flux_diag as bfd

bfd.configure_logging()          # INFO: string sums, contributions, result
bfd.configure_logging("DEBUG")   # adds per-direction progress
```

This touches only the `berry_flux_diag` logger, never the root logger, and
calling it twice replaces the handler rather than duplicating messages.

---

## 🔧 Installation

The recommended workflow is:

1. **Clone this repository**
2. **Install the package (with the dependency options you want)**

### Clone the GitHub repository

To get started, clone the repository and move into the project directory:

```bash
git clone https://github.com/pabigail/berry-flux-diag.git
cd berry-flux-diag
```

### ⚙️ Installation Options

berry-flux-diag offers four optional installation modes:

1. Quantum ESPRESSO — [QE]
    
dependencies:
- `qeschema`
- `h5py`

    ```bash
    pip install '.[QE]'
    ```

2. VASP — [VASP]

No dependencies beyond the base install (`numpy`, `pymatgen`). The PAW
reconstruction `VASPParser` needs is done in NumPy by `berry_flux_diag.paw`,
so it runs anywhere, including Apple Silicon Macs. The extra is kept,
empty, so that existing install commands still work.

    ```bash
    pip install '.[VASP]'
    ```

3. VASP with atomate2 jobflows — [VASP\_atomate2]
    
dependencies:
- `atomate2`
- `jobflow`
- `monty`

    ```bash
    pip install '.[VASP_atomate2]'
    ```

4. All supported workflows — [all]
   ```bash
    pip install '.[all]'
    ```

> [!NOTE]
> **conda users:** take NumPy and its BLAS from the same channel. A
> `defaults` NumPy running against a `conda-forge` OpenBLAS can abort
> with `Fatal Python error: Aborted` inside the overlap matrix products.
> Installing both from conda-forge fixes it.

---

## PAW reconstruction for VASP

A WAVECAR holds pseudo-wavefunctions, which are orthonormal only under the
PAW overlap operator. `VASPParser` adds back the augmentation contribution
inside each PAW sphere before the overlaps are taken. This used to be done
by `pawpyseed`, which needs the Intel MKL and has not been maintained since
2021. It is now done by `berry_flux_diag.paw`, a NumPy port of exactly the
part of pawpyseed that was used.

The port was checked against pawpyseed's own C code, compiled with a small
stand-in for the few MKL calls it makes. On the BaTiO₃ case in `tests/`
(6×6×6 mesh, 20 occupied bands) the momentum grid is identical and every
reconstructed coefficient agrees to 1.5×10⁻¹⁴ relative, which is rounding
from a different summation order. The polarization it gives at pawpyseed's
grid, 45.8377 µC/cm², matches the pawpyseed figure of 45.84.

### Acknowledgement

`berry_flux_diag/paw.py` is derived from
[**pawpyseed**](https://github.com/kylebystrom/pawpyseed) by Kyle Bystrom
and coauthors, © 2017 Kyle Bystrom, distributed under the BSD 3-Clause
License. Its `Pseudopotential` and `CoreRegion` classes are copied
verbatim, and the rest is a translation of pawpyseed's C:
- `read_wavecar` (reader.c);
- `get_projector_list`, `setup_site` and `onto_projector` (projector.c);
- `get_momentum_grid` and `fullwf_reciprocal` (momentum.c);
- the splines, Y_lm and Talman's spherical Bessel transform they use
  (utils.c, sbt.c).

The docstring of each function names the C function it reproduces, and
pawpyseed's full license notice is in the module docstring. If you use the
VASP path, please also cite pawpyseed:

> K. Bystrom, D. Broberg, S. Dwaraknath, K. A. Persson, and M. Asta,
> "Pawpyseed: Perturbation-extrapolation band shifting corrections for
> point defect calculations," arXiv:1904.11572 (2019).

### Momentum grid cutoff

The coefficients are expressed on one G grid shared by every k-point, with
cutoff `VASPParser.MOMENTUM_ENCUT`. It defaults to 4 × the run's ENCUT,
the physically motivated basis size. It used to be pinned at 1000 eV, and
`momentum_encut=1000` reproduces numbers from before the change. For
BaTiO₃ (µC/cm²):

| | electronic | ionic | total |
|---|---|---|---|
| `VASPParser`, 4 × ENCUT = 2720 eV (default) | 17.13 | 28.65 | 45.79 |
| `VASPParser`, 1000 eV (before) | 17.18 | 28.65 | 45.84 |

A convergence scan supports the default:

| Cutoff | G vectors | Electronic term |
|---|---|---|
| 3 × ENCUT | 14111 | 17.1446 |
| 4 × ENCUT | 21671 | 17.1337 |
| 6 × ENCUT | 39955 | 17.1297 |

The steps between these rows shrink roughly as cutoff⁻⁴, which puts
4 × ENCUT within about 0.005 µC/cm² of converged for BaTiO₃. The shift is
material-dependent, so pass a larger `momentum_encut` to check a new
system.

---

## Testing

```bash
pip install '.[QE,test]'
pytest
```

Without the VASP data this runs 375 tests in about 15 seconds. The VASP
regression test, the spin-polarized and IBZ BaTiO₃ tests, the FeBiO₃
AFM and noncollinear tests and the LiNbO₃ chain tests (82 tests in all)
skip, and the QE regression test runs on inputs committed in `tests/`. WAVECAR files are too large to commit and POTCARs
cannot be redistributed, so to run the VASP regression test too, point
it at a pair of run directories:

```bash
export BFD_VASP_BATIO3_POL=/path/to/polar/run
export BFD_VASP_BATIO3_NP=/path/to/nonpolar/run
pytest
```

The spin-polarized tests (`tests/test_spin_batio3.py`) compare spin and
non-spin BaTiO₃ in both codes, and the IBZ tests (`tests/test_ibz_batio3.py`)
compare the IBZ runs, unfolded, against the full-BZ runs. Both read
`batio3_spin_ibz_runs`, made for them:

```bash
export BFD_BATIO3_SPIN_RUNS=/path/to/batio3_spin_ibz_runs
pytest            # with both: 408 tests, about 8 minutes
```

The FeBiO₃ tests (`tests/test_febio3_afm_vasp.py`) are the magnetic case:
G-type antiferromagnetic FeBiO₃ in VASP, spin-polarized DFT+U at U = 0 and
5.3 eV, each on the full BZ and on the 23-point IBZ that the moments leave
the two structures. They check the band counts, the exactness of the
unfolding, the IBZ runs' states and polarizations against the full-BZ
runs', and pin all four polarizations. They read the runs in
`febio3_spin_ibz_runs/VASP_AFM`:

```bash
export BFD_FEBIO3_AFM_VASP=/path/to/febio3_spin_ibz_runs/VASP_AFM
pytest tests/test_febio3_afm_vasp.py   # 29 tests, about 8 minutes, ~25 GB of memory
```

The noncollinear tests come in two parts. `tests/test_noncollinear.py`
always runs: it checks the spinor WAVECAR reader against pymatgen, and
checks on synthetic states that collinear states written as spinors give
the collinear polarization, unchanged by rotating the spin axis.
`tests/test_febio3_ncl_vasp.py` reruns the G-type AFM FeBiO₃ structures
in `vasp_ncl`, with and without spin-orbit coupling, at U = 0 and 5.3 eV.
It checks that without SOC the result is the collinear polarization to
within 0.06 µC/cm², that SOC raises it by about 1%, and pins all four
polarizations. It reads the runs in `febio3_spin_ibz_runs/VASP_NCL`:

```bash
export BFD_FEBIO3_NCL_VASP=/path/to/febio3_spin_ibz_runs/VASP_NCL
pytest tests/test_febio3_ncl_vasp.py   # 12 tests, about 8 minutes
```

The chain tests (`tests/test_chain_polarization.py`) check
`Overlaps.chain_polarization`. Its bookkeeping is tested on synthetic
electronic changes, which always run. With the data, it is also tested on
LiNbO₃ in VASP, where a polar structure is paired with rigid translations of
the non-polar one:

- a chain through a translation reproduces the direct pair;
- a chain recovers the branch that a 0.79 Å pair misses by one quantum.

```bash
export BFD_LINBO3_RUNS=/path/to/linbo3_ibz_interp_runs
pytest tests/test_chain_polarization.py   # 19 tests, about 3 minutes
```

`tests/reference/` pins the BaTiO₃ results for each path. To regenerate a
fixture deliberately — never to make a failing test pass:

```bash
python tests/capture_reference.py vasp \
    --pol-dir "$BFD_VASP_BATIO3_POL" --np-dir "$BFD_VASP_BATIO3_NP"
```

---

## License

BSD 3-Clause; see [LICENSE](https://github.com/pabigail/berry-flux-diag/blob/main/LICENSE). `berry_flux_diag/paw.py` includes
code derived from pawpyseed, also BSD 3-Clause, whose notice is
reproduced in that file.
