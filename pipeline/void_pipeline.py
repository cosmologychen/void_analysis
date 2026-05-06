"""
Unified void finder pipeline.
Runs void finder, structures output, and converts Voronoi density to grid.

Usage:
    # Run complete pipeline
    result = void_pipeline(
        finder='VoidFinder',
        mnu=0.06,
        redshift=0.5,
    )

    # With custom halo catalog
    result = void_pipeline(
        finder='vsquared',
        halo_catalog=halo_cat,
        mnu=0.06,
        redshift=0.5,
    )
"""

import os
import numpy as np
from typing import Optional, Dict, Any, Union
from dataclasses import dataclass


@dataclass
class PipelineResult:
    """Result from void finder pipeline."""
    finder: str
    mnu: float
    redshift: float
    void_catalog_path: Optional[str] = None
    structured_path: Optional[str] = None
    voronoi_density_path: Optional[str] = None
    cic_density_path: Optional[str] = None
    status: str = 'pending'
    message: str = ''
    skipped_steps: list = None

    def __post_init__(self):
        if self.skipped_steps is None:
            self.skipped_steps = []


def void_pipeline(
    finder: str,
    mnu: Optional[float] = None,
    redshift: Optional[float] = None,
    halo_catalog: Optional[Any] = None,
    halo_positions: Optional[np.ndarray] = None,
    output_dir: Optional[str] = None,
    box_size: float = 512.0,
    grid_size: int = 256,
    overwrite: bool = False,
    skip_structure: bool = False,
    skip_voronoi: bool = False,
    run_finder: bool = True,
    num_cpus: int = 1,
    **kwargs,) -> PipelineResult:
    """
    Unified void finder pipeline.

    This function orchestrates the complete void finding workflow:
    1. Check if results already exist (skip if so, unless overwrite=True)
    2. Run the appropriate void finder (VoidFinder, vsquared, or VIDE)
    3. Structure the void catalog (associate halos with voids)
    4. Convert Voronoi density to grid (for vsquared and VIDE)

    Parameters:
        finder: Void finder name ('VoidFinder', 'vsquared', or 'VIDE')
        mnu: Neutrino mass in eV (required if halo_catalog not provided)
        redshift: Redshift value (required if halo_catalog not provided)
        halo_catalog: Pre-loaded halo catalog dict with 'positions', 'velocities', 'masses', 'ids'
        halo_positions: Halo positions array (N, 3), alternative to halo_catalog
        output_dir: Output directory for void finder results
        box_size: Box size in Mpc/h
        grid_size: Grid size for Voronoi density conversion
        overwrite: If True, overwrite existing results
        skip_structure: If True, skip structuring step
        skip_voronoi: If True, skip Voronoi density conversion
        run_finder: If True, run void finder; if False, only structure existing results
        num_cpus: Number of CPUs for parallel processing (default: 1)
        **kwargs: Additional arguments passed to specific void finder

    Returns:
        PipelineResult: Object containing paths and status information

    Examples:
        # Basic usage with mnu and redshift
        result = void_pipeline(
            finder='VoidFinder',
            mnu=0.06,
            redshift=0.5,
        )

        # With custom halo positions
        result = void_pipeline(
            finder='vsquared',
            halo_positions=positions,
            mnu=0.06,
            redshift=0.5,
        )

        # Only structure existing void catalog
        result = void_pipeline(
            finder='VIDE',
            mnu=0.06,
            redshift=0.5,
            run_finder=False,
        )
    """
    from ..utils.path_builder import (
        build_void_catalog_path,
        build_structured_path,
        build_density_path,
    )
    from ..utils.structure import structure_voids
    from ..io.halo_reader import load_halo_catalog

    finder = _normalize_finder_name(finder)

    if mnu is None or redshift is None:
        if halo_catalog is not None and 'mnu' in halo_catalog and 'redshift' in halo_catalog:
            mnu = halo_catalog['mnu']
            redshift = halo_catalog['redshift']
        else:
            raise ValueError("mnu and redshift must be provided")

    result = PipelineResult(
        finder=finder,
        mnu=mnu,
        redshift=redshift,
    )

    void_catalog_path = build_void_catalog_path(finder, mnu, redshift)
    structured_path = build_structured_path(finder, mnu, redshift)
    
    if finder in ('vsquared', 'VIDE'):
        voronoi_density_path = build_density_path(mnu, redshift, 'Voronoi')
        cic_density_path = None
    else:
        voronoi_density_path = None
        cic_density_path = build_density_path(mnu, redshift, 'cic')

    void_catalog_dir = os.path.dirname(void_catalog_path)
    
    result.void_catalog_path = void_catalog_path
    result.structured_path = structured_path
    result.voronoi_density_path = voronoi_density_path
    result.cic_density_path = cic_density_path

    if halo_positions is None:
        if halo_catalog is None:
            print(f"Loading halo catalog for mnu={mnu}, z={redshift}...")
            halo_catalog = load_halo_catalog(mnu, redshift, mini=True)
        halo_positions = halo_catalog['positions']

    if run_finder:
        void_exists = os.path.exists(void_catalog_path) or (
            os.path.exists(void_catalog_dir) and 
            any(f.endswith('.fits') for f in os.listdir(void_catalog_dir) if os.path.isfile(os.path.join(void_catalog_dir, f)))
        )
        if void_exists and not overwrite:
            print(f"Void catalog already exists: {void_catalog_path}")
            print("Skipping void finder run. Use overwrite=True to re-run.")
            result.skipped_steps.append('void_finder')
        else:
            print(f"Running {finder} void finder...")
            finder_result = _run_finder(
                finder=finder,
                halo_positions=halo_positions,
                mnu=mnu,
                redshift=redshift,
                output_dir=output_dir,
                box_size=box_size,
                num_cpus=num_cpus,
                **kwargs,
            )
            if finder_result.get('status') == 'error':
                result.status = 'error'
                result.message = finder_result.get('message', 'Unknown error')
                return result
            if 'void_catalog_path' in finder_result:
                result.void_catalog_path = finder_result['void_catalog_path']

    if not skip_structure:
        structured_exists = os.path.exists(structured_path)
        if structured_exists and not overwrite:
            print(f"Structured catalog already exists: {structured_path}")
            print("Skipping structuring. Use overwrite=True to re-run.")
            result.skipped_steps.append('structure')
        else:
            print("Structuring void catalog...")
            structure_result = structure_voids(
                finder=finder,
                mnu=mnu,
                redshift=redshift,
                void_path=result.void_catalog_path,
                halo_catalog=halo_catalog,
                base_dir=None,
                overwrite=overwrite,
            )
            result.structured_path = structure_result.get('structured_path', structured_path)

    if not skip_voronoi and finder in ('vsquared', 'VIDE'):
        voronoi_exists = os.path.exists(voronoi_density_path)
        if voronoi_exists and not overwrite:
            print(f"Voronoi density field already exists: {voronoi_density_path}")
            print("Skipping Voronoi conversion. Use overwrite=True to re-run.")
            result.skipped_steps.append('voronoi_conversion')
        else:
            print("Converting Voronoi density to grid...")
            voronoi_result = _convert_voronoi(
                finder=finder,
                mnu=mnu,
                redshift=redshift,
                halo_positions=halo_positions,
                grid_size=grid_size,
                box_size=box_size,
                output_dir=output_dir,
                **kwargs,
            )
            if voronoi_result is not None:
                result.voronoi_density_path = voronoi_result.get('density_path', voronoi_density_path)

    if finder == 'VoidFinder' and cic_density_path is not None:
        cic_exists = os.path.exists(cic_density_path)
        if cic_exists and not overwrite:
            print(f"CIC density field already exists: {cic_density_path}")
            print("Skipping CIC density computation. Use overwrite=True to re-run.")
            result.skipped_steps.append('cic_density')
        else:
            print("Computing CIC density field...")
            from ..io.density_field import compute_cic_density
            compute_cic_density(
                positions=halo_positions,
                grid_size=grid_size,
                box_size=box_size,
                save=True,
                mnu=mnu,
                redshift=redshift,
            )
            print(f"CIC density field saved to: {cic_density_path}")

    result.status = 'success'
    result.message = f"Pipeline completed. Skipped steps: {result.skipped_steps}"

    print(f"\nPipeline completed!")
    print(f"  Void catalog: {result.void_catalog_path}")
    print(f"  Structured: {result.structured_path}")
    if result.voronoi_density_path:
        print(f"  Voronoi density: {result.voronoi_density_path}")
    if result.cic_density_path:
        print(f"  CIC density: {result.cic_density_path}")

    return result


def _normalize_finder_name(finder: str) -> str:
    """Normalize finder name to standard form."""
    finder_lower = finder.lower()
    if finder_lower in ('voidfinder', 'vf'):
        return 'VoidFinder'
    elif finder_lower in ('vsquared', 'vast', 'v^2', 'v2'):
        return 'vsquared'
    elif finder_lower in ('vide', 'dive'):
        return 'VIDE'
    elif finder_lower in ('dtvoid', 'dtv'):
        return 'DTVoid'
    else:
        raise ValueError(f"Unknown finder: {finder}. Use 'VoidFinder', 'vsquared', 'VIDE' or 'DTVoid'")


def _run_finder(
    finder: str,
    halo_positions: np.ndarray,
    mnu: float,
    redshift: float,
    output_dir: Optional[str],
    box_size: float,
    num_cpus: int = 1,
    **kwargs,) -> Dict[str, Any]:
    """Run the appropriate void finder."""
    from ..utils.path_builder import CATALOG_DIR, build_void_catalog_path, ensure_dir_exists

    if output_dir is None:
        from ..utils.path_builder import _build_finder_path
        output_dir = os.path.join(CATALOG_DIR, _build_finder_path(finder, mnu, redshift))
    
    if output_dir.endswith('.fits') or output_dir.endswith('.txt'):
        output_dir = os.path.dirname(output_dir)

    ensure_dir_exists(output_dir)

    if finder == 'VoidFinder':
        from ..io.voidfinder import run_voidfinder
        return run_voidfinder(
            positions=halo_positions,
            output_dir=output_dir,
            box_size=box_size,
            num_cpus=num_cpus,
            mnu=mnu,
            redshift=redshift,
            **kwargs,
        )
    elif finder == 'vsquared':
        from ..io.vsquared import run_vsquared
        return run_vsquared(
            positions=halo_positions,
            output_dir=output_dir,
            box_size=box_size,
            num_cpus=num_cpus,
            mnu=mnu,
            redshift=redshift,
            **kwargs,
        )
    elif finder == 'VIDE':
        from ..io.vide import run_vide
        return run_vide(
            halo_catalog=halo_positions,
            output_dir=output_dir,
            box_size=box_size,
            num_cpus=num_cpus,
            mnu=mnu,
            redshift=redshift,
            **kwargs,
        )
    elif finder == 'DTVoid':
        from ..io.dtvoid import run_dtvoid
        from ..utils.path_builder import build_void_catalog_path
        output_path = build_void_catalog_path('DTVoid', mnu, redshift)
        return run_dtvoid(
            positions=halo_positions,
            output_path=output_path,
            box_size=box_size,
            mnu=mnu,
            redshift=redshift,
            **kwargs,
        )
    else:
        return {'status': 'error', 'message': f'Unknown finder: {finder}'}


def _convert_voronoi(
    finder: str,
    mnu: float,
    redshift: float,
    halo_positions: np.ndarray,
    grid_size: int,
    box_size: float,
    output_dir: Optional[str],
    **kwargs,) -> Optional[Dict[str, Any]]:
    """Convert Voronoi tessellation to grid density field."""
    from ..utils.path_builder import build_density_path

    if finder == 'vsquared':
        from ..io.vsquared import convert_voronoi_to_grid
        tessellation_path = kwargs.get('tessellation_path')
        if tessellation_path is None:
            print("Warning: tessellation_path not provided for vsquared Voronoi conversion")
            return None
        density_field, cell_size, gs = convert_voronoi_to_grid(
            tessellation_path=tessellation_path,
            particle_positions=halo_positions,
            mnu=mnu,
            redshift=redshift,
            grid_size=grid_size,
            box_size=box_size,
        )
        return {
            'density_path': build_density_path(mnu, redshift, 'Voronoi'),
            'cell_size': cell_size,
            'grid_size': gs,
        }

    elif finder == 'VIDE':
        from ..io.vide import convert_voronoi_to_grid
        sample_dir = kwargs.get('sample_dir')
        if sample_dir is None:
            print("Warning: sample_dir not provided for VIDE Voronoi conversion")
            return None
        density_field, cell_size, gs = convert_voronoi_to_grid(
            sample_dir=sample_dir,
            mnu=mnu,
            redshift=redshift,
            grid_size=grid_size,
            box_size=box_size,
        )
        return {
            'density_path': build_density_path(mnu, redshift, 'Voronoi'),
            'cell_size': cell_size,
            'grid_size': gs,
        }

    return None


def check_status(
    finder: str,
    mnu: float,
    redshift: float,
) -> Dict[str, bool]:
    """
    Check which pipeline steps have been completed.

    Parameters:
        finder: Void finder name
        mnu: Neutrino mass
        redshift: Redshift

    Returns:
        dict: Status of each step
            - void_catalog: True if void catalog exists
            - structured: True if structured catalog exists
            - voronoi_density: True if Voronoi density field exists
    """
    from ..utils.path_builder import (
        build_void_catalog_path,
        build_structured_path,
        build_density_path,
    )

    finder = _normalize_finder_name(finder)

    void_path = build_void_catalog_path(finder, mnu, redshift)
    structured_path = build_structured_path(finder, mnu, redshift)
    if finder == 'VoidFinder':
        density_path = build_density_path(mnu, redshift, 'CIC')
    else:
        density_path = build_density_path(mnu, redshift, 'Voronoi')

    return {
        'void_catalog': os.path.exists(void_path),
        'structured': os.path.exists(structured_path),
        'density': os.path.exists(density_path),
        'void_catalog_path': void_path,
        'structured_path': structured_path,
        'density_path': density_path,
    }


__all__ = [
    'void_pipeline',
    'check_status',
    'PipelineResult',
]
