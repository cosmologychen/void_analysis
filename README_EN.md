# Void Analysis Library

A cosmological void analysis toolkit for statistical analysis of voids in simulations.

## Features

- **Multi-finder support**: VoidFinder, vsquared (Voronoi), VIDE (DIVE), **DTVoid (DIVE C++ version)**
- **Density field generation**: CIC (Cloud-In-Cell), Voronoi tessellation
- **CUBE data support**: Read CUBE simulation Fortran binary format halo and density field data
- **Structured data**: Unified void catalog format with full and mini versions, using efficient **CSR (Compressed Sparse Row)** flattened storage architecture for massive I/O speedup.
- **Flexible filtering**: R_min (minimum radius), n_min (minimum halos), n_density (number density), **jk_region (64-zone spatial Jackknife partitions)**.
- **Fortran acceleration**: VDP and AM correlation functions use OpenMP parallelization with full **Periodic Boundary Conditions (PBC)** support, 1000x+ speedup.
- **Statistical Rigor**: MCMC fitting supports **Full Covariance Matrix** input and built-in **Anderson-Hartlap correction**, ideal for error analysis estimated from Jackknife samples.
- **Configurable paths**: Support environment variables and runtime configuration, no hardcoded paths

## Analysis Modules

| Module | Abbreviation | Function | Acceleration |
|--------|--------------|----------|--------------|
| `void_contour` | VDP | Void density contours, radial density profiles | Fortran OpenMP (~2000x) |
| `size_function` | VSF | Void size distribution function | - |
| `halo_statistics` | VHCF | Void-halo statistics (mass, velocity anisotropy) | - |
| `angular_momentum` | AM | Angular momentum (mass-weighted/unweighted), direction correlation | Fortran OpenMP |
| `am_distance_correlation` | AM_dist | Angular momentum-distance correlation | Fortran OpenMP |
| `void_halo_xi` | VV_xi/HH_xi/VHCF_xi | Two-point correlation | corrfunc |
| `significance` | - | Void significance testing | - |

## Installation

### Python Version Requirements

**Important**: This library supports Python 3.8 and Python 3.12, but using the VIDE finder requires Python 3.8:

- **Python 3.8**: Full support for all features, including VIDE finder
- **Python 3.12**: Supports VoidFinder and vsquared finders, but not VIDE

**Reason**: VIDE uses the `imp` module, which was removed in Python 3.12.

### Configure VIDE Environment

If you need to use the VIDE finder, use the Python 3.8 environment:

```bash
# Activate Python 3.8 virtual environment
source /path/to/venv_void/bin/activate

# Set Python path
export PYTHONPATH=/path/to/MassiveNus/tools:$PYTHONPATH

# Set matplotlib config directory (to avoid permission issues)
export MPLCONFIGDIR=/tmp/mpl_config
```

### Install Dependencies

```bash
pip install -e .
```

## Path Configuration

This library supports three path configuration methods (in order of priority):

### 1. Environment Variables

```bash
export MASSIVENUS_BASE_DIR=/path/to/MassiveNus
export MASSIVENUS_DATA_DIR=/path/to/data
export MASSIVENUS_RESULT_DIR=/path/to/results
export MASSIVENUS_VAST_PATH=/path/to/VAST/python
export MASSIVENUS_VIDE_PATH=/path/to/vide_public/build
export MASSIVENUS_VENV_PYTHON=/path/to/venv/bin/python
export MASSIVENUS_CUBE_DATA_DIR=/path/to/CUBE/data
```

### 2. Runtime Configuration

```python
from void_analysis import init_config

init_config(
    base_dir='/custom/result/Void',
    data_dir='/custom/DATA',
    cube_data_dir='/custom/CUBE/data',
    vast_path='/custom/VAST/python',
    vide_path='/custom/vide_public/build',
    venv_python='/custom/venv/bin/python',
)
```

### 3. Default Values

Automatically detected from project structure, no manual configuration needed.

## Quick Start

### 1. Load CUBE Data

```python
from void_analysis import (
    load_CUBE_halo_catalog,
    load_CUBE_halo_catalog_by_params,
    load_CUBE_density_field,
    load_CUBE_density_field_by_params,
    list_available_CUBE_simulations,
)

# List available simulations
sims = list_available_CUBE_simulations()
print(f'Found {len(sims)} simulations')

# Load halo data by sim_id
halo = load_CUBE_halo_catalog_by_params('m000_01_500_512_1_0.0_2')
print(f'Halo count: {halo["nhalo"]}')

# Or specify file path directly
halo = load_CUBE_halo_catalog('/path/to/0.000_halo_560_1.bin')

# Load density field
density, cell_size, grid_size = load_CUBE_density_field_by_params('m000_01_500_512_1_0.0_2')
```

### 2. Run Complete Pipeline

```python
from void_analysis.pipeline import void_pipeline, check_status

# Complete workflow: run finder -> structure -> Voronoi gridding
result = void_pipeline(
    finder='VoidFinder',  # or 'vsquared', 'VIDE'
    mnu=0.06,
    redshift=0.5,
    overwrite=False,      # skip if exists
)

# Check pipeline status
status = check_status('VoidFinder', 0.06, 0.5)
# Returns: {'void_catalog': True, 'structured': True, 'voronoi_density': False, ...}
```

### 3. Generate Structured Void Data

```python
from void_analysis.utils.structure import structure_voids

result = structure_voids(
    finder='VoidFinder',
    mnu=0.0,
    redshift=0.0,
)
```

### 4. Load Structured Data with Filters

```python
from void_analysis.utils.structure import load_structured_void

voids = load_structured_void(
    finder='VoidFinder',
    mnu=0.0,
    redshift=0.0,
    R_min=10.0,        # Minimum radius filter (Mpc/h)
    n_min=5,           # Minimum halo count filter
    n_density=1e-5,    # Number density filter (number/(Mpc/h)^3)
    box_size=512.0,
    use_mini=False,    # True=halo IDs only, False=full halo info
)
```

### 5. Run Analysis (with Abbreviations)

```python
from void_analysis.analysis import (
    VDP, VSF, VHCF, AM, AM_dist, VV_xi, HH_xi, VHCF_xi,
    void_density_contour, void_size_function, void_halo_statistics,
)

# Using abbreviations
vdp = VDP(void_catalog=voids, density_field=density_field)
vsf = VSF(void_catalog=voids)
vhcf = VHCF(void_catalog=voids, halo_catalog=halo_cat)
am = AM(void_catalog=voids, halo_stats_data=vhcf, weighted=True)

# Or using full names
vdp = void_density_contour(void_catalog=voids, density_field=density_field)
```

### 6. Run Pipeline (with Abbreviations)

```python
from void_analysis.pipeline import VDP, VSF, VHCF, AM, AM_dist

# Complete workflow: load -> analyze -> save -> plot
result = VDP(finder='VoidFinder', mnu=0.06, redshift=0.5)
result = VSF(finder='VoidFinder', mnu=0.06, redshift=0.5)
result = VHCF(finder='VoidFinder', mnu=0.06, redshift=0.5)
result = AM(finder='VoidFinder', mnu=0.06, redshift=0.5, weighted=True)
```

### 7. Plotting (with Abbreviations)

```python
from void_analysis.plot import VDP, VSF, AM, VV_xi

# Plot results
VDP(data, save_path='vdp.png')
VSF(data, save_path='vsf.png')
AM(data, save_path='am.png')
VV_xi(data, save_path='xi.png')
```

## CUBE Data Format

CUBE simulation data uses Fortran stream format:

### Halo Catalog File

Filename format: `0.000_halo_560_1.bin`

```fortran
! Fortran data structure
type type_halo_catalog_header
   integer nhalo_tot, nhalo, ninfo
   real linking_parameter
endtype

type type_halo_catalog_array
   real hmass        ! mass (particle count)
   real xv(6)        ! [x, y, z, vx, vy, vz]
endtype
```

### Density Field File

Filename format: `0.000_delta_c_1.bin`

- Format: real4 binary array
- Shape: (ng, ng, ng), default ng=512
- Content: delta = rho/rho_mean - 1

### Directory Structure

```
{CUBE_DATA_DIR}/
├── m000_01_500_512_1_0.0_2/
│   ├── 0.000_delta_c_1.bin
│   └── 0.000_halo_560_1.bin
├── m000_02_500_512_1_0.0_2/
│   └── ...
├── m050_01_500_512_1_0.05_2/
│   └── ...
└── m100_01_500_512_1_0.1_2/
    └── ...
```

## Abbreviation Reference

| Abbreviation | Full Name | Description |
|--------------|-----------|-------------|
| VDP | void_density_profile | Void density profile |
| VSF | void_size_function | Void size function |
| VHCF | void_halo_cross_correlation | Void-halo cross-correlation |
| AM | angular_momentum | Angular momentum |
| AM_dist | am_distance | AM-distance correlation |
| VV_xi | void_void_xi | Void-void two-point correlation |
| HH_xi | halo_halo_xi | Halo-halo two-point correlation |
| VHCF_xi | void_halo_xi | Void-halo two-point correlation |

## Data Structure

### Full Structured Data

```python
{
    'void_id': array,           # Void ID
    'x', 'y', 'z': array,       # Void center coordinates
    'radius': array,            # Void radius
    'n_halos': array,           # Number of halos in each void
    'halo_ids': array[void_id]->array,  # Halo IDs per void
    'halo_pos': array[void_id]->array,  # Halo positions per void
    'halo_vel': array[void_id]->array,  # Halo velocities per void
    'halo_mass': array[void_id]->array, # Halo masses per void
    'finder': str,              # Finder name
    'mnu': float,               # Neutrino mass
    'redshift': float,          # Redshift
}
```

### Mini Structured Data

Contains only `'void_id', 'x', 'y', 'z', 'radius', 'n_halos', 'halo_ids'` for memory-sensitive scenarios.

## File Naming Convention

```
{type}_{finder}_{mnu}_{z}.npz
```

Examples:
- `VDP_VoidFinder_mnv0.06000_0.500.npz`
- `AM_w_VoidFinder_mnv0.06000_0.500.npz` (w=weighted, uw=unweighted)
- `VV_xi_VoidFinder_mnv0.06000_0.500.npz`

## Directory Structure

```
{BASE_DIR}/
├── VoidCatalog/                # Original voids
│   └── {finder}/{mnu}_{z}/void_catalog.fits
└── analysis/                   # Analysis results
    ├── structured/{finder}/{mnu}_{z}/void_structured*.npz
    ├── VDP/{finder}/{mnu}_{z}/
    ├── VSF/
    ├── VHCF/
    ├── AM/
    ├── AM_distance/
    ├── VHCF_xi/
    ├── VV_xi/
    ├── HH_xi/
    └── plots/

{DATA_DIR}/
└── density/                    # Density fields
    ├── cic/{mnu}_{z}/density_cic*.bin
    └── Voronoi/{mnu}_{z}/density_Voronoi*.bin

{CUBE_DATA_DIR}/                # CUBE simulation data
├── m000_01_500_512_1_0.0_2/
│   ├── 0.000_delta_c_1.bin
│   └── 0.000_halo_560_1.bin
└── ...
```

## Fortran Acceleration Module

### VDP (Void Density Profile)

Uses OpenMP parallelization for void density profile calculation, achieving ~**2000x** speedup:

| Implementation | Time for 2300 voids |
|----------------|---------------------|
| Python | ~40 minutes (2400s) |
| **Fortran OpenMP (8 threads)** | **~1.2 seconds** |

Usage:
```python
from void_analysis.analysis.void_contour import void_density_contour

result = void_density_contour(
    void_catalog=voids,
    density_field=density_field,
    density_file='/path/to/density.bin',  # Provide this to enable Fortran acceleration
    n_threads=8,
    verbose=1
)
# result['mean_density']: (n_voids, n_bins) - all void profiles
# result['acceleration']: 'fortran' or 'python'
```

Python for flexible statistics:
```python
# Get all void profiles
mean_density = result['mean_density']  # (n_voids, n_bins)

# Flexible Python statistics
mean_profile = np.mean(mean_density, axis=0)      # Mean profile
std_profile = np.std(mean_density, axis=0)        # Standard deviation
median_profile = np.median(mean_density, axis=0)  # Median
# Group by radius, filter by density, etc...
```

### AM Correlation Functions

Angular momentum correlation functions use Fortran OpenMP for O(N²) parallel computation:

```python
from void_analysis.fortran import am_distance_correlation, use_fortran

L_dot, L_prod, cos_angle, n_pairs = am_distance_correlation(
    positions, Lx, Ly, Lz, L_mag, r_edges
)
```

### Fortran Module Structure

| Function | Purpose |
|----------|---------|
| `compute_vdp` | VDP calculation |
| `am_direction_correlation` | AM direction correlation |
| `am_magnitude_correlation` | AM magnitude correlation |
| `am_distance_correlation` | AM distance correlation |

**Note**: Two-point correlation functions (`count_pairs_*`) should use the `corrfunc` package, which is faster and more mature than hand-written Fortran.

## Two-Point Correlation Function

Three types of two-point correlation using Landy-Szalay estimator:

$$\xi(r) = \frac{DD - 2DR + RR}{RR}$$

| Type | DD pairs | DR pairs | RR pairs |
|------|----------|----------|----------|
| void-void | void-void | void-random | random-random |
| halo-halo | halo-halo | halo-random | random-random |
| halo-void | halo-void | halo-random_void | random_halo-random_void |

Recommended to use `corrfunc` package for highly optimized implementation:
```python
import corrfunc

xi = corrfunc.xi(
    ra1, dec1, cz1,  # Data 1
    ra2, dec2, cz2,  # Data 2
    ra_random, dec_random, cz_random,  # Random sample
    ...
)
```

## Dependencies

- numpy
- scipy
- halotools
- astropy
- corrfunc (recommended for two-point correlation functions)
