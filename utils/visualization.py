"""
Void visualization utilities.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import PatchCollection
from typing import Optional, Dict, Any, Tuple, List


def void_visual(
    voids: Dict[str, Any],
    mode: str = 'density',
    density_field: Optional[np.ndarray] = None,
    halo_positions: Optional[np.ndarray] = None,
    halo_masses: Optional[np.ndarray] = None,
    slice_axis: str = 'z',
    slice_range: Tuple[float, float] = (0, 512),
    box_size: float = 512.0,
    M_min: float = 1e11,
    figsize: Tuple[float, float] = (12, 10),
    cmap: str = 'viridis',
    void_alpha: float = 0.3,
    dpi: int = 100,
    save_path: Optional[str] = None,
    clim: Optional[Tuple[float, float]] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Visualize voids with density field or halo distribution as background.

    Parameters:
        voids: Dictionary containing void data (x, y, z, radius) in Mpc/h
        mode: 'density' for density field background, 'halo' for halo distribution
        density_field: 3D density field array (required if mode='density')
        halo_positions: Halo positions (N, 3) array (required if mode='halo') in Mpc/h
        halo_masses: Halo masses (N,) array (required if mode='halo')
        slice_axis: Axis to slice along ('x', 'y', or 'z'), default='z'
        slice_range: Slice range for specified axis in Mpc/h
        box_size: Box size in Mpc/h
        M_min: Minimum halo mass for mode='halo' (default: 1e11)
        figsize: Figure size
        cmap: Colormap for density field
        void_alpha: Transparency of void circles
        dpi: DPI for saving figure
        save_path: Path to save figure (optional)
        clim: Color limits for density field, default=None
        show: Whether to display the plot, default=True

    Returns:
        matplotlib Figure object
    """
    # Extract void coordinates and radii, supporting both structured and flat formats
    if 'center' in voids:
        void_x = voids['center'][:, 0]
        void_y = voids['center'][:, 1]
        void_z = voids['center'][:, 2]
    elif all(k in voids for k in ('x', 'y', 'z')):
        void_x = voids['x']
        void_y = voids['y']
        void_z = voids['z']
    else:
        raise KeyError(f"Void catalog must contain 'center' array or 'x', 'y', 'z' keys. Found: {list(voids.keys())}")

    if 'radius' in voids:
        void_radius = voids['radius']
    elif 'R' in voids:
        void_radius = voids['R']
    else:
        raise KeyError(f"Void catalog must contain 'radius' or 'R' key. Found: {list(voids.keys())}")

    slice_min, slice_max = slice_range
    
    # Filter voids in the slice
    if slice_axis == 'z':
        in_slice = (void_z >= slice_min) & (void_z < slice_max)
        void_x_slice = void_x[in_slice]
        void_y_slice = void_y[in_slice]
        void_radius_slice = void_radius[in_slice]
        xlabel = 'X [Mpc/h]'
        ylabel = 'Y [Mpc/h]'
        title_axis = f'z: {slice_min:.0f} - {slice_max:.0f} Mpc/h'
        
    elif slice_axis == 'y':
        in_slice = (void_y >= slice_min) & (void_y < slice_max)
        void_x_slice = void_x[in_slice]
        void_z_slice = void_z[in_slice]
        void_radius_slice = void_radius[in_slice]
        xlabel = 'X [Mpc/h]'
        ylabel = 'Z [Mpc/h]'
        title_axis = f'y: {slice_min:.0f} - {slice_max:.0f} Mpc/h'
        # Swap void coordinates for plotting
        void_x_slice, void_y_slice = void_x_slice, void_z_slice
        
    elif slice_axis == 'x':
        in_slice = (void_x >= slice_min) & (void_x < slice_max)
        void_y_slice = void_y[in_slice]
        void_z_slice = void_z[in_slice]
        void_radius_slice = void_radius[in_slice]
        xlabel = 'Y [Mpc/h]'
        ylabel = 'Z [Mpc/h]'
        title_axis = f'x: {slice_min:.0f} - {slice_max:.0f} Mpc/h'
        # Swap void coordinates for plotting
        void_x_slice, void_y_slice = void_y_slice, void_z_slice
        
    else:
        raise ValueError(f"Unknown slice_axis: {slice_axis}. Use 'x', 'y', or 'z'")

    fig, ax = plt.subplots(figsize=figsize)

    if mode == 'density':
        if density_field is None:
            raise ValueError("density_field is required for mode='density'")
        
        grid_size = density_field.shape[0]
        cell_size = box_size / grid_size
        
        # Convert slice range to grid indices
        if slice_axis == 'z':
            slice_min_idx = int(slice_min / cell_size)
            slice_max_idx = int(slice_max / cell_size)
            density_slice = np.mean(density_field[:, :, slice_min_idx:slice_max_idx], axis=2)
            density_slice = density_slice.T
        elif slice_axis == 'y':
            slice_min_idx = int(slice_min / cell_size)
            slice_max_idx = int(slice_max / cell_size)
            density_slice = np.mean(density_field[:, slice_min_idx:slice_max_idx, :], axis=1)
            density_slice = density_slice.T
        else:  # slice_axis == 'x'
            slice_min_idx = int(slice_min / cell_size)
            slice_max_idx = int(slice_max / cell_size)
            density_slice = np.mean(density_field[slice_min_idx:slice_max_idx, :, :], axis=0)
            density_slice = density_slice.T
        
        extent = [0, box_size, 0, box_size]
        
        # Explicitly handle clim for vmin/vmax
        vmin = clim[0] if clim is not None else None
        vmax = clim[1] if (clim is not None and len(clim) > 1) else None
        print(vmin,vmax)
        
        im = ax.imshow(density_slice, origin='lower', extent=extent, 
                       cmap=cmap, aspect='equal', vmin=vmin, vmax=vmax)
        cbar = plt.colorbar(im, ax=ax, label=r'Density ($\delta$)')
        
    elif mode == 'halo':
        if halo_positions is None or halo_masses is None:
            raise ValueError("halo_positions and halo_masses are required for mode='halo'")
        
        mask_mass = halo_masses >= M_min
        if slice_axis == 'z':
            mask_slice = (halo_positions[:, 2] >= slice_min) & (halo_positions[:, 2] < slice_max)
            plot_x = halo_positions[mask_mass & mask_slice, 0]
            plot_y = halo_positions[mask_mass & mask_slice, 1]
        elif slice_axis == 'y':
            mask_slice = (halo_positions[:, 1] >= slice_min) & (halo_positions[:, 1] < slice_max)
            plot_x = halo_positions[mask_mass & mask_slice, 0]
            plot_y = halo_positions[mask_mass & mask_slice, 2]
        else:  # slice_axis == 'x'
            mask_slice = (halo_positions[:, 0] >= slice_min) & (halo_positions[:, 0] < slice_max)
            plot_x = halo_positions[mask_mass & mask_slice, 1]
            plot_y = halo_positions[mask_mass & mask_slice, 2]
        
        ax.scatter(plot_x, plot_y, s=np.log10(halo_masses[mask_mass & mask_slice] / M_min + 1) * 5, 
                   c='blue', alpha=0.3, label=f'Halo (M > {M_min:.0e})')
        ax.set_xlim(0, box_size)
        ax.set_ylim(0, box_size)
        ax.legend(loc='upper right')
        
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'density' or 'halo'")

    colors = plt.cm.Set3(np.linspace(0, 1, len(void_x_slice)))
    
    for i, (x, y, r) in enumerate(zip(void_x_slice, void_y_slice, void_radius_slice)):
        # Draw void circle
        circle = Circle((x, y), r, fill=True, facecolor=colors[i % len(colors)],
                        edgecolor='red', alpha=void_alpha, linewidth=0.5)
        ax.add_patch(circle)
        # Draw void center
        ax.scatter(x, y, s=10, c='red', marker='x', alpha=1.0)

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    
    title = f'Void Visualization ({title_axis})\n'
    title += f'{len(void_x_slice)} voids in slice, {len(void_x)} total'
    ax.set_title(title, fontsize=14)

    ax.set_aspect('equal')

    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def void_visual_multi(
    voids: Dict[str, Any],
    mode: str = 'density',
    density_field: Optional[np.ndarray] = None,
    halo_positions: Optional[np.ndarray] = None,
    halo_masses: Optional[np.ndarray] = None,
    slice_axis: str = 'z',
    n_slices: int = 4,
    box_size: float = 512.0,
    M_min: float = 1e11,
    figsize_per_slice: Tuple[float, float] = (6, 5),
    cmap: str = 'viridis',
    void_alpha: float = 0.3,
    save_path: Optional[str] = None,
    clim: Optional[Tuple[float, float]] = (-1.0, 3.0),
    show: bool = True,
) -> plt.Figure:
    """
    Visualize voids in multiple slices along specified axis.

    Parameters:
        voids: Dictionary containing void data (x, y, z, radius) in Mpc/h
        mode: 'density' or 'halo'
        density_field: 3D density field (required for mode='density')
        halo_positions: Halo positions (N, 3) in Mpc/h
        halo_masses: Halo masses (N,)
        slice_axis: Axis to slice along ('x', 'y', or 'z'), default='z'
        n_slices: Number of slices
        box_size: Box size in Mpc/h
        M_min: Minimum halo mass for mode='halo'
        figsize_per_slice: Figure size per slice
        cmap: Colormap
        void_alpha: Void circle transparency
        save_path: Path to save figure
        clim: Color limits for density field, default=None
        show: Whether to display the plot, default=True

    Returns:
        matplotlib Figure object
    """
    edges = np.linspace(0, box_size, n_slices + 1)
    
    fig, axes = plt.subplots(1, n_slices, figsize=(figsize_per_slice[0] * n_slices, figsize_per_slice[1]))
    
    if n_slices == 1:
        axes = [axes]

    # Calculate global limits if needed for consistent scaling across slices
    global_vmin, global_vmax = None, None
    if mode == 'density' and density_field is not None:
        if clim is not None:
            global_vmin, global_vmax = clim
        
        if global_vmin is None:
            global_vmin = np.min(density_field)
        if global_vmax is None:
            # For multi-slice, calculate max from the actual slices being shown
            # to avoid being skewed by extreme outliers in the full 3D volume
            global_vmax = -np.inf
            grid_size = density_field.shape[0]
            cell_size = box_size / grid_size
            for i in range(n_slices):
                slice_min_idx = int(edges[i] / cell_size)
                slice_max_idx = int(edges[i+1] / cell_size)
                if slice_axis == 'z':
                    s = np.mean(density_field[:, :, slice_min_idx:slice_max_idx], axis=2)
                elif slice_axis == 'y':
                    s = np.mean(density_field[:, slice_min_idx:slice_max_idx, :], axis=1)
                else:
                    s = np.mean(density_field[slice_min_idx:slice_max_idx, :, :], axis=0)
                global_vmax = max(global_vmax, np.max(s))

    for i, ax in enumerate(axes):
        slice_min, slice_max = edges[i], edges[i + 1]

        # Extract void coordinates and radii, supporting both structured and flat formats
        if 'center' in voids:
            void_x = voids['center'][:, 0]
            void_y = voids['center'][:, 1]
            void_z = voids['center'][:, 2]
        elif all(k in voids for k in ('x', 'y', 'z')):
            void_x = voids['x']
            void_y = voids['y']
            void_z = voids['z']
        else:
            raise KeyError(f"Void catalog must contain 'center' array or 'x', 'y', 'z' keys. Found: {list(voids.keys())}")

        if 'radius' in voids:
            void_radius = voids['radius']
        elif 'R' in voids:
            void_radius = voids['R']
        else:
            raise KeyError(f"Void catalog must contain 'radius' or 'R' key. Found: {list(voids.keys())}")

        # Filter voids in the slice
        if slice_axis == 'z':
            in_slice = (void_z >= slice_min) & (void_z < slice_max)
            void_x_slice = void_x[in_slice]
            void_y_slice = void_y[in_slice]
            void_radius_slice = void_radius[in_slice]
            xlabel = 'X [Mpc/h]'
            ylabel = 'Y [Mpc/h]'
            title_axis = f'z: {slice_min:.0f}-{slice_max:.0f}'
            
        elif slice_axis == 'y':
            in_slice = (void_y >= slice_min) & (void_y < slice_max)
            void_x_slice = void_x[in_slice]
            void_z_slice = void_z[in_slice]
            void_radius_slice = void_radius[in_slice]
            xlabel = 'X [Mpc/h]'
            ylabel = 'Z [Mpc/h]'
            title_axis = f'y: {slice_min:.0f}-{slice_max:.0f}'
            # Swap void coordinates for plotting
            void_x_slice, void_y_slice = void_x_slice, void_z_slice
            
        elif slice_axis == 'x':
            in_slice = (void_x >= slice_min) & (void_x < slice_max)
            void_y_slice = void_y[in_slice]
            void_z_slice = void_z[in_slice]
            void_radius_slice = void_radius[in_slice]
            xlabel = 'Y [Mpc/h]'
            ylabel = 'Z [Mpc/h]'
            title_axis = f'x: {slice_min:.0f}-{slice_max:.0f}'
            # Swap void coordinates for plotting
            void_x_slice, void_y_slice = void_y_slice, void_z_slice
            
        else:
            raise ValueError(f"Unknown slice_axis: {slice_axis}. Use 'x', 'y', or 'z'")

        if mode == 'density' and density_field is not None:
            grid_size = density_field.shape[0]
            cell_size = box_size / grid_size
            slice_min_idx = int(slice_min / cell_size)
            slice_max_idx = int(slice_max / cell_size)
            
            if slice_axis == 'z':
                density_slice = np.mean(density_field[:, :, slice_min_idx:slice_max_idx], axis=2)
            elif slice_axis == 'y':
                density_slice = np.mean(density_field[:, slice_min_idx:slice_max_idx, :], axis=1)
            else:  # slice_axis == 'x'
                density_slice = np.mean(density_field[slice_min_idx:slice_max_idx, :, :], axis=0)
            
            density_slice = density_slice.T
            
            extent = [0, box_size, 0, box_size]
            # Use global_vmin/vmax for consistent scaling
            im = ax.imshow(density_slice, origin='lower', extent=extent, 
                           cmap=cmap, aspect='equal', vmin=global_vmin, vmax=global_vmax)
            
        elif mode == 'halo' and halo_positions is not None and halo_masses is not None:
            mask_mass = halo_masses >= M_min
            if slice_axis == 'z':
                mask_slice = (halo_positions[:, 2] >= slice_min) & (halo_positions[:, 2] < slice_max)
                plot_x = halo_positions[mask_mass & mask_slice, 0]
                plot_y = halo_positions[mask_mass & mask_slice, 1]
            elif slice_axis == 'y':
                mask_slice = (halo_positions[:, 1] >= slice_min) & (halo_positions[:, 1] < slice_max)
                plot_x = halo_positions[mask_mass & mask_slice, 0]
                plot_y = halo_positions[mask_mass & mask_slice, 2]
            else:  # slice_axis == 'x'
                mask_slice = (halo_positions[:, 0] >= slice_min) & (halo_positions[:, 0] < slice_max)
                plot_x = halo_positions[mask_mass & mask_slice, 1]
                plot_y = halo_positions[mask_mass & mask_slice, 2]
            
            ax.scatter(plot_x, plot_y, s=1, c='blue', alpha=0.3)
            ax.set_xlim(0, box_size)
            ax.set_ylim(0, box_size)

        colors = plt.cm.Set3(np.linspace(0, 1, max(len(void_x_slice), 1)))
        for j, (x, y, r) in enumerate(zip(void_x_slice, void_y_slice, void_radius_slice)):
            # Draw void circle
            circle = Circle((x, y), r, fill=True, facecolor=colors[j % len(colors)],
                            edgecolor='red', alpha=void_alpha, linewidth=0.5)
            ax.add_patch(circle)
            # Draw void center
            ax.scatter(x, y, s=10, c='red', marker='x', alpha=1.0)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f'{title_axis}\n{len(void_x_slice)} voids')
        ax.set_aspect('equal')

    # Add a single shared colorbar for the entire figure (only for density mode)
    if mode == 'density' and 'im' in locals():
        fig.subplots_adjust(right=0.9)
        cax = fig.add_axes([0.92, 0.2, 0.02, 0.6])
        fig.colorbar(im, cax=cax, label=r'Density ($\delta$)')

    plt.tight_layout(rect=[0, 0, 0.9, 1])
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_density_slice_with_voids(
    voids: Dict[str, Any],
    density_field: np.ndarray,
    slice_axis: str = 'z',
    slice_h: int = 0,
    slice_l: int = 0,
    box_size: float = 512.0,
    figsize: Tuple[float, float] = (12, 10),
    cmap: str = 'viridis',
    void_alpha: float = 0.3,
    dpi: int = 100,
    save_path: Optional[str] = None,
    clim: Tuple[float, float] = (-1.3, None),
    show: bool = True,
) -> plt.Figure:
    """
    Plot density field slice with voids overlaid, using grid units for slicing.

    Parameters:
        voids: Dictionary containing void data (x, y, z, radius) in Mpc/h
        density_field: 3D density field array
        slice_axis: Axis to slice along ('x', 'y', or 'z'), default='z'
        slice_h: Central slice index in grid units
        slice_l: Slice thickness in grid units (default=0, single slice)
        box_size: Box size in Mpc/h
        figsize: Figure size
        cmap: Colormap for density field
        void_alpha: Transparency of void circles
        dpi: DPI for saving figure
        save_path: Path to save figure (optional)
        clim: Color limits for density field, default=(-1.3, None)
        show: Whether to display the plot, default=True

    Returns:
        matplotlib Figure object
    """
    # Convert grid units to physical units (Mpc/h)
    grid_size = density_field.shape[0]
    cell_size = box_size / grid_size
    
    # Calculate slice boundaries in grid units
    slice_min_idx = max(0, slice_h - slice_l)
    slice_max_idx = min(grid_size, slice_h + slice_l + 1)
    
    # Convert to physical units
    slice_min = slice_min_idx * cell_size
    slice_max = slice_max_idx * cell_size
    
    # Use the existing void_visual function with the calculated slice range
    return void_visual(
        voids=voids,
        mode='density',
        density_field=density_field,
        slice_axis=slice_axis,
        slice_range=(slice_min, slice_max),
        box_size=box_size,
        figsize=figsize,
        cmap=cmap,
        void_alpha=void_alpha,
        dpi=dpi,
        save_path=save_path,
        clim=clim,
        show=show
    )
