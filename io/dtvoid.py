"""
DTVoid (DIVE: Delaunay trIangulation Void findEr) interface.
Provides runner and loader for the DIVE C++ executable.
"""

import os
import subprocess
import numpy as np
from typing import Optional, Dict, Any, Tuple

from ..utils.config import get_path
from ..utils.structure import  structure_voids

FINDER_NAME = 'DTVoid'
FINDER_VERSION = '1.0'

def _get_dtvoid_executable() -> str:
    """Get path to the DIVE executable."""
    # Assuming DTVoid is in the same tools directory as void_analysis
    root = get_path('TOOLS_DIR')
    return str(root / 'DTVoid' / 'DIVE')

def load_dtvoid(void_path: str) -> Dict[str, Any]:
    """
    Load DTVoid output text file directly.
    
    The DIVE output format is: x y z radius (space separated)
    
    Parameters:
        void_path: Path to the .txt catalog
        
    Returns:
        dict: {
            'finder': 'DTVoid',
            'data': {
                'x': np.ndarray,
                'y': np.ndarray,
                'z': np.ndarray,
                'radius': np.ndarray
            },
            'path': void_path
        }
    """
    if not os.path.exists(void_path):
        raise FileNotFoundError(f"DTVoid catalog not found: {void_path}")
    
    try:
        # DIVE output: x y z radius
        data = np.loadtxt(void_path)
        if data.ndim == 1 and data.size == 4:
            data = data.reshape(1, 4)
        elif data.ndim == 1 and data.size == 0:
            data = np.zeros((0, 4))
            
        return {
            'finder': 'DTVoid',
            'data': {
                'x': data[:, 0],
                'y': data[:, 1],
                'z': data[:, 2],
                'radius': data[:, 3]
            },
            'path': void_path
        }
    except Exception as e:
        raise ValueError(f"Error reading DTVoid catalog {void_path}: {e}")

def run_dtvoid(halo_catalog: Dict[str, Any],
                mnu: float,
                redshift: float,
               box_size: float = 512.0,
               **kwargs) -> Dict[str, Any]:
    """
    Run DTVoid (DIVE) void finder.

    Parameters:
        halo_catalog: Full halo catalog dict from load_halo_catalog()
        mnu: Neutrino mass
        redshift: Redshift
        box_size: Simulation box size

    Returns:
        dict: Status and output info
    """
    executable = _get_dtvoid_executable()
    if not os.path.exists(executable):
        return {
            'status': 'error',
            'message': f"DTVoid executable not found at {executable}. Please compile DIVE first."
        }

    positions = halo_catalog['positions']

    output_dir = '~/tmp/dtvoid/'
    os.makedirs(output_dir, exist_ok=True)

    # Create temporary input file
    input_file = os.path.join(output_dir, f"input_dtvoid_{os.getpid()}.txt")
    output_path = os.path.join(output_dir, f"output_dtvoid_{os.getpid()}.txt")
    np.savetxt(input_file, positions, fmt='%.6f')
    
    # Construct command: DIVE -i input -o output -l 0 -u box_size
    cmd = [
        executable,
        '-i', input_file,
        '-o', output_path,
        '-l', '0',
        '-u', str(box_size)
    ]
    
    print(f"Executing: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        # Cleanup temporary input
        if os.path.exists(input_file):
            os.remove(input_file)
            
        structure_voids(finder='DTVoid', mnu=mnu, redshift=redshift, void_path=output_path, halo_catalog=halo_catalog, box_size=box_size)
        if os.path.exists(output_path):
            os.remove(output_path)
    except subprocess.CalledProcessError as e:
        if os.path.exists(input_file):
            os.remove(input_file)
        return {
            'status': 'error',
            'message': f"DTVoid failed: {e.stderr}",
            'stdout': e.stdout
        }
    except Exception as e:
        if os.path.exists(input_file):
            os.remove(input_file)
        return {
            'status': 'error',
            'message': f"Unexpected error running DTVoid: {e}"
        }

__all__ = ['FINDER_NAME', 'FINDER_VERSION', 'load_dtvoid', 'run_dtvoid']
