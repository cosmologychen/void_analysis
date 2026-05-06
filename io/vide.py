"""
VIDE (Void IDentification and Examination) void finder interface.

Reader and runner for VIDE void finder.
Supports Voronoi tessellation density field generation via DIVE.

Usage:
    # Load void catalog
    result = load_vide(sample_dir='/path/to/VIDE/output/')

    # Run VIDE finder
    result = run_vide(
        halo_catalog='path/to/halo_catalog.dat',
        output_dir='/path/to/output',
        box_size=512.0,
    )

    # Convert Voronoi to grid density
    density_field = convert_voronoi_to_grid(
        sample_dir='/path/to/VIDE/output/',
        mnu=0.06,
        redshift=0.5,
    )
"""

import os
import subprocess
import numpy as np
from typing import Optional, Dict, Any, Tuple
from astropy.table import Table

from ..utils.config import get_path

FINDER_NAME = 'VIDE'
FINDER_VERSION = '1.0'


def _get_vide_path() -> str:
    return str(get_path('VIDE_PATH'))

def _get_venv_python() -> str:
    return str(get_path('VENV_PYTHON'))


def _get_vide_pipeline_script() -> str:
    vide_path = _get_vide_path()
    return os.path.join(vide_path, 'lib.linux-x86_64-3.8', 'void_pipeline', '__main__.py')


def load_vide(sample_dir: str, portion: str = 'central', load_particles: bool = False) -> Dict[str, Any]:
    """
    Load VIDE void catalog.

    Parameters:
        sample_dir: Path to VIDE output directory
        portion: 'central' or 'all' (void hierarchy level)
        load_particles: If True, also load particle data

    Returns:
        dict: {
            'finder': 'VIDE',
            'data': astropy Table with void properties,
            'header': metadata,
            'path': sample_dir,
            'portion': portion,
        }
    """
    try:
        import vide.voidUtil.catalogUtil as catalogUtil
        has_vide = True
    except ImportError:
        has_vide = False

    if has_vide:
        return _load_vide_with_vide(sample_dir, portion, load_particles)
    else:
        return _load_vide_text(sample_dir, portion)


def _load_vide_with_vide(sample_dir: str, portion: str, load_particles: bool) -> Dict[str, Any]:
    """Load using vide_public library."""
    import vide.voidUtil.catalogUtil as catalogUtil
    catalog = catalogUtil.loadVoidCatalog(sample_dir, dataPortion=portion, loadParticles=load_particles)
    voids_list = catalog.voids
    n_voids = len(voids_list)

    void_id = np.zeros(n_voids, dtype=int)
    core_particle = np.zeros(n_voids, dtype=int)
    core_dens = np.zeros(n_voids)
    zone_vol = np.zeros(n_voids)
    zone_num_part = np.zeros(n_voids)
    num_zones = np.zeros(n_voids, dtype=int)
    void_vol = np.zeros(n_voids)
    num_part = np.zeros(n_voids, dtype=int)
    dens_con = np.zeros(n_voids)
    void_prob = np.zeros(n_voids)
    x = np.zeros(n_voids)
    y = np.zeros(n_voids)
    z = np.zeros(n_voids)
    radius = np.zeros(n_voids)
    ra = np.zeros(n_voids)
    dec = np.zeros(n_voids)

    for i, v in enumerate(voids_list):
        void_id[i] = v.voidID
        core_particle[i] = v.coreParticle
        core_dens[i] = v.coreDens
        zone_vol[i] = v.zoneVol
        zone_num_part[i] = v.zoneNumPart
        num_zones[i] = v.numZones
        void_vol[i] = v.voidVol
        num_part[i] = v.numPart
        dens_con[i] = v.densCon
        void_prob[i] = v.voidProb
        x[i] = v.macrocenter[0]
        y[i] = v.macrocenter[1]
        z[i] = v.macrocenter[2]
        radius[i] = v.radius if v.radius > 0 else (3 * v.voidVol / (4 * np.pi)) ** (1/3)
        ra[i] = v.RA
        dec[i] = v.Dec

    table = Table({
        'void_id': void_id, 'x': x, 'y': y, 'z': z, 'radius': radius,
        'core_particle': core_particle, 'core_dens': core_dens, 'zone_vol': zone_vol,
        'zone_num_part': zone_num_part, 'num_zones': num_zones, 'void_vol': void_vol,
        'num_part': num_part, 'dens_con': dens_con, 'void_prob': void_prob,
        'RA': ra, 'Dec': dec,
    })

    return {'finder': FINDER_NAME, 'data': table, 'header': {'box_size': catalog.boxLen, 'ranges': catalog.ranges},
            'path': sample_dir, 'portion': portion, 'n_voids': n_voids}


def _load_vide_text(sample_dir: str, portion: str) -> Dict[str, Any]:
    """Load from text files (fallback)."""
    import pickle
    sample_info_file = os.path.join(sample_dir, 'sample_info.dat')
    if not os.path.exists(sample_info_file):
        raise FileNotFoundError(f"sample_info.dat not found in {sample_dir}")
    with open(sample_info_file, 'rb') as f:
        sample = pickle.load(f)
    full_name = sample.fullName

    void_desc_file = os.path.join(sample_dir, f"voidDesc_{portion}_{full_name}.out")
    macrocenter_file = os.path.join(sample_dir, f"macrocenters_{portion}_{full_name}.out")

    with open(void_desc_file, 'r') as f:
        lines = f.readlines()
    n_voids = sum(1 for line in lines if not line.startswith('#'))

    void_ids = np.zeros(n_voids, dtype=int)
    void_vol = np.zeros(n_voids)
    dens_con = np.zeros(n_voids)
    void_prob = np.zeros(n_voids)
    x = np.zeros(n_voids)
    y = np.zeros(n_voids)
    z = np.zeros(n_voids)
    radius = np.zeros(n_voids)

    i = 0
    for line in open(void_desc_file):
        if line.startswith('#'): continue
        parts = line.split()
        if len(parts) < 11: continue
        void_ids[i] = int(parts[1])
        void_vol[i] = float(parts[7])
        dens_con[i] = float(parts[9])
        void_prob[i] = float(parts[10])
        i += 1

    i = 0
    for line in open(macrocenter_file):
        parts = line.split()
        if len(parts) < 4: continue
        x[i] = float(parts[1])
        y[i] = float(parts[2])
        z[i] = float(parts[3])
        i += 1

    radius = np.where(void_vol > 0, (3 * void_vol / (4 * np.pi)) ** (1/3), 0)

    table = Table({'void_id': void_ids, 'x': x, 'y': y, 'z': z, 'radius': radius,
                   'void_vol': void_vol, 'dens_con': dens_con, 'void_prob': void_prob})

    return {'finder': FINDER_NAME, 'data': table, 'header': {'sample_name': full_name},
            'path': sample_dir, 'portion': portion, 'n_voids': n_voids}


def get_vide_particles(sample_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load particle data from VIDE sample directory."""
    try:
        import vide.voidUtil.catalogUtil as catalogUtil
        part_data, _, _, _, _, _ = catalogUtil.loadPart(sample_dir)
        part_vel = catalogUtil.loadPartVel(sample_dir)
        return part_data, part_vel
    except ImportError:
        raise ImportError("vide_public library required for particle loading")


def get_vide_particle_volumes(sample_dir: str, sample_name: Optional[str] = None) -> np.ndarray:
    """
    Load Voronoi cell volumes for each particle from VIDE output.
    
    VIDE stores particle volumes in vol_{sample_name}.dat file.
    These are the Voronoi cell volumes computed by ZOBOV.
    
    Parameters:
        sample_dir: Path to VIDE sample directory
        sample_name: Sample name (if None, will try to detect from sample_info.dat)
    
    Returns:
        np.ndarray: Voronoi cell volumes for each particle (in (Mpc/h)^3)
    """
    import pickle
    
    if sample_name is None:
        sample_info_path = os.path.join(sample_dir, 'sample_info.dat')
        if os.path.exists(sample_info_path):
            with open(sample_info_path, 'rb') as f:
                sample_info = pickle.load(f)
            sample_name = sample_info.fullName
        else:
            raise ValueError(f"Cannot determine sample name. Please provide sample_name parameter.")
    
    vol_file = os.path.join(sample_dir, f"vol_{sample_name}.dat")
    if not os.path.exists(vol_file):
        raise FileNotFoundError(f"VIDE volume file not found: {vol_file}")
    
    with open(vol_file, 'rb') as f:
        _ = np.fromfile(f, dtype=np.int32, count=1)
        volumes = np.fromfile(f, dtype=np.float32)
    
    return volumes.astype(np.float64)


def run_vide(halo_catalog, output_dir: str = None, sample_name: str = 'vid_sample',
              box_size: float = 512.0, particle_type: str = 'halo',
              num_cpus: int = 1, mnu: float = 0.0, redshift: float = 0.0,
              **kwargs) -> Dict[str, Any]:
    """Run VIDE void finder pipeline.

    Parameters:
        halo_catalog: Halo positions array (N, 3) or path to particle file
        output_dir: Output directory
        sample_name: Sample name prefix
        box_size: Box size in Mpc/h
        particle_type: 'halo' or 'galaxy'
        num_cpus: Number of CPUs
        mnu: Neutrino mass (for output filename)
        redshift: Redshift (for output filename)
        **kwargs: Additional arguments
    """
    if output_dir is None:
        from ..utils.path_builder import build_void_catalog_path
        output_dir = build_void_catalog_path('VIDE', mnu, redshift)
    if output_dir.endswith('.fits') or output_dir.endswith('.dat') or output_dir.endswith('.txt'):
        output_dir = os.path.dirname(output_dir)

    os.makedirs(output_dir, exist_ok=True)

    if isinstance(halo_catalog, np.ndarray):
        particle_file = os.path.join(output_dir, 'particles.dat')
        os.makedirs(os.path.dirname(output_dir), exist_ok=True)
        n_particles = halo_catalog.shape[0]
        if halo_catalog.shape[1] == 3:
            velocities = np.zeros((n_particles, 3))
            masses = np.ones(n_particles)
            combined = np.column_stack([
                halo_catalog[:, 0],
                halo_catalog[:, 1],
                halo_catalog[:, 2],
                velocities[:, 0],
                velocities[:, 1],
                velocities[:, 2],
                masses
            ])
            np.savetxt(particle_file, combined, fmt='%.6f', delimiter=',')
        else:
            np.savetxt(particle_file, halo_catalog, fmt='%.6f', delimiter=',')
    else:
        particle_file = os.path.abspath(halo_catalog)

    param_file = _create_vide_param_file(output_dir, sample_name, particle_file, box_size, num_cpus, particle_type)
    sample_dir = os.path.join(output_dir, f'sample_{sample_name}')
    os.makedirs(sample_dir, exist_ok=True)

    venv_python = _get_venv_python()
    vide_pipeline_script = _get_vide_pipeline_script()
    vide_path = _get_vide_path()
    
    cmd = [venv_python, vide_pipeline_script, param_file]
    env = os.environ.copy()
    env['PYTHONPATH'] = os.path.join(vide_path, 'lib.linux-x86_64-3.8') + ':' + env.get('PYTHONPATH', '')
    env['MPLCONFIGDIR'] = '/tmp/mpl_config'

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=86400)
        if result.returncode == 0:
            from ..utils.path_builder import format_mnu, format_redshift
            mnu_str = format_mnu(mnu)
            z_str = format_redshift(redshift)
            void_catalog_path = os.path.join(output_dir, f'void_catalog_VIDE_{mnu_str}_{z_str}.fits')
            
            return {
                'status': 'success', 
                'sample_dir': sample_dir, 
                'param_file': param_file, 
                'void_catalog_path': void_catalog_path,
                'message': 'VIDE completed'
            }
        else:
            error_msg = result.stderr if result.stderr else result.stdout
            return {'status': 'error', 'message': f"VIDE failed: {error_msg}"}
    except subprocess.TimeoutExpired:
        return {'status': 'error', 'message': 'VIDE timed out after 24 hours'}
    except Exception as e:
        return {'status': 'error', 'message': f"VIDE error: {str(e)}"}


def _create_vide_param_file(output_path: str, sample_name: str, particle_file: str, box_size: float, num_cpus: int = 1, particle_type: str = 'halo') -> str:
    """Create VIDE parameter file."""
    import os
    param_file = os.path.join(output_path, f'vide_params_{sample_name}.py')
    data_format = 'multidark'
    content = f"""import numpy as np
from vide.backend.classes import Sample

newSample = Sample(dataFile="{particle_file}",
                   dataFormat="{data_format}",
                   dataUnit=1,
                   fullName="{sample_name}",
                   nickName="{sample_name}",
                   dataType="simulation",
                   zBoundary=(0.0, 1.0),
                   zRange=(0.0, 1.0),
                   zBoundaryMpc=(0.0, 300.0),
                   boxLen={box_size},
                   usePecVel=False,
                   omegaM=0.27,
                   subsample="1.0",
                   numSubvolumes=1,
                   mySubvolume="11")

dataSampleList = [newSample]
workDir = "{output_path}"
inputDataDir = "{os.path.dirname(particle_file)}"
logDir = "{output_path}/logs"
figDir = "{output_path}/figs"
nproc = {num_cpus}
startCatalogStage = 1
endCatalogStage = 3
continueRun = False
minPart = 100
minVoidVolume = 0.0001
nprocZobov = {num_cpus}
FofNmin = 32
FofLinkLen = 0.2
boxSize = np.array([{box_size}, {box_size}, {box_size}])
"""
    with open(param_file, 'w') as f:
        f.write(content)
    return param_file


def convert_voronoi_to_grid(sample_dir: str, mnu: float, redshift: float,
                            grid_size: int = 256, box_size: float = 512.0,
                            sample_name: Optional[str] = None) -> Tuple[np.ndarray, float, int]:
    """
    Convert VIDE Voronoi tessellation to grid density field and save.

    Parameters:
        sample_dir: Path to VIDE output directory
        mnu: Neutrino mass in eV
        redshift: Redshift value
        grid_size: Number of grid cells per dimension
        box_size: Box size in Mpc/h
        sample_name: Sample name (if None, will auto-detect)

    Returns:
        tuple: (density_field, cell_size, grid_size)
    """
    from .density_field import convert_vide_voronoi_to_grid

    return convert_vide_voronoi_to_grid(
        sample_dir=sample_dir,
        mnu=mnu,
        redshift=redshift,
        grid_size=grid_size,
        box_size=box_size,
        sample_name=sample_name,
    )


__all__ = ['FINDER_NAME', 'FINDER_VERSION', 'load_vide', 'get_vide_particles', 'run_vide',
           'convert_voronoi_to_grid']
