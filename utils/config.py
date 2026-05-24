"""
Configuration module for void_analysis library.

Supports path configuration through:
1. Runtime configuration via init_config() (highest priority)
2. Environment variables with VoidAnalysis_ prefix
3. Environment variables with MASSIVENUS_ prefix (legacy, lower priority)
4. Default values (lowest priority)

Environment variables (new):
    VoidAnalysis_BASE_DIR: Base directory for the project
    VoidAnalysis_RESULT_DIR: Directory for results
    VoidAnalysis_DATA_DIR: Directory for input data
    VoidAnalysis_TOOLS_DIR: Directory for tools
    VoidAnalysis_VAST_PATH: Path to VAST python library
    VoidAnalysis_VIDE_PATH: Path to VIDE build directory
    VoidAnalysis_VENV_PYTHON: Path to Python virtual environment for VIDE
    VoidAnalysis_MASSIVENUS_DATA_DIR: Directory for halo catalog
    VoidAnalysis_CUBE_DATA_DIR: Directory for CUBE simulation data

Environment variables (legacy, backward compatible):
    MASSIVENUS_BASE_DIR, MASSIVENUS_RESULT_DIR, MASSIVENUS_DATA_DIR,
    MASSIVENUS_TOOLS_DIR, MASSIVENUS_VAST_PATH, MASSIVENUS_VIDE_PATH,
    MASSIVENUS_VENV_PYTHON, MASSIVENUS_HALO_CATALOG_DIR, MASSIVENUS_CUBE_DATA_DIR
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any


_project_root: Optional[Path] = None
_config: Dict[str, Path] = {}


def _detect_project_root() -> Path:
    """Detect project root directory from current file location."""
    current = Path(__file__).resolve()
    return current.parent.parent.parent.parent


def _get_default_configs() -> Dict[str, Path]:
    """Get default path configurations."""
    root = _project_root or _detect_project_root()
    return {
        'BASE_DIR': root / 'result' / 'Void',
        'RESULT_DIR': root / 'result',
        'DATA_DIR': root / 'DATA',
        'TOOLS_DIR': root / 'tools',
        'VAST_PATH': root / 'tools' / 'void_finer' / 'VAST' / 'python',
        'VIDE_PATH': root / 'tools' / 'vide_public' / 'build',
        'VENV_PYTHON': root / 'tools' / 'venv_void' / 'bin' / 'python',
        'HALO_CATALOG_DIR': root / 'DATA' / 'HaloCatalog',
        'CUBE_DATA_DIR': root / 'CUBE' / 'data',
    }


_ENV_MAPPING = {
    'VoidAnalysis_BASE_DIR': 'BASE_DIR',
    'VoidAnalysis_RESULT_DIR': 'RESULT_DIR',
    'VoidAnalysis_DATA_DIR': 'DATA_DIR',
    'VoidAnalysis_TOOLS_DIR': 'TOOLS_DIR',
    'VoidAnalysis_VAST_PATH': 'VAST_PATH',
    'VoidAnalysis_VIDE_PATH': 'VIDE_PATH',
    'VoidAnalysis_VENV_PYTHON': 'VENV_PYTHON',
    'VoidAnalysis_MASSIVENUS_DATA_DIR': 'HALO_CATALOG_DIR',
    'VoidAnalysis_CUBE_DATA_DIR': 'CUBE_DATA_DIR',
}

# 兼容旧版 MASSIVENUS_ 前缀环境变量（向后兼容）
_LEGACY_ENV_MAPPING = {
    'MASSIVENUS_BASE_DIR': 'BASE_DIR',
    'MASSIVENUS_RESULT_DIR': 'RESULT_DIR',
    'MASSIVENUS_DATA_DIR': 'DATA_DIR',
    'MASSIVENUS_TOOLS_DIR': 'TOOLS_DIR',
    'MASSIVENUS_VAST_PATH': 'VAST_PATH',
    'MASSIVENUS_VIDE_PATH': 'VIDE_PATH',
    'MASSIVENUS_VENV_PYTHON': 'VENV_PYTHON',
    'MASSIVENUS_HALO_CATALOG_DIR': 'HALO_CATALOG_DIR',
    'MASSIVENUS_CUBE_DATA_DIR': 'CUBE_DATA_DIR',
}


def init_config(
    base_dir: Optional[str] = None,
    result_dir: Optional[str] = None,
    data_dir: Optional[str] = None,
    tools_dir: Optional[str] = None,
    vast_path: Optional[str] = None,
    vide_path: Optional[str] = None,
    venv_python: Optional[str] = None,
    halo_catalog_dir: Optional[str] = None,
    cube_data_dir: Optional[str] = None,
    project_root: Optional[str] = None,
) -> None:
    """
    Initialize configuration with custom paths.
    
    Parameters:
        base_dir: Base directory for void results (default: {project_root}/result/Void)
        result_dir: Directory for all results (default: {project_root}/result)
        data_dir: Directory for input data (default: {project_root}/DATA)
        tools_dir: Directory for tools (default: {project_root}/tools)
        vast_path: Path to VAST python library
        vide_path: Path to VIDE build directory
        venv_python: Path to Python virtual environment for VIDE
        halo_catalog_dir: Directory for halo catalog files
        cube_data_dir: Directory for CUBE simulation data
        project_root: Project root directory (auto-detected if not specified)
    """
    global _project_root, _config
    
    if project_root:
        _project_root = Path(project_root)
    
    defaults = _get_default_configs()
    
    if base_dir:
        _config['BASE_DIR'] = Path(base_dir)
    if result_dir:
        _config['RESULT_DIR'] = Path(result_dir)
    if data_dir:
        _config['DATA_DIR'] = Path(data_dir)
    if tools_dir:
        _config['TOOLS_DIR'] = Path(tools_dir)
    if vast_path:
        _config['VAST_PATH'] = Path(vast_path)
    if vide_path:
        _config['VIDE_PATH'] = Path(vide_path)
    if venv_python:
        _config['VENV_PYTHON'] = Path(venv_python)
    if halo_catalog_dir:
        _config['HALO_CATALOG_DIR'] = Path(halo_catalog_dir)
    if cube_data_dir:
        _config['CUBE_DATA_DIR'] = Path(cube_data_dir)


def get_path(name: str) -> Path:
    """
    Get a path configuration value.

    Priority: runtime config > new env var (VoidAnalysis_*) > legacy env var (MASSIVENUS_*) > default

    Parameters:
        name: Configuration key name

    Returns:
        Path object for the configuration
    """
    if name in _config:
        return _config[name]

    # 检查新版 VoidAnalysis_ 前缀环境变量
    for env_name, config_name in _ENV_MAPPING.items():
        if config_name == name:
            env_value = os.environ.get(env_name)
            if env_value:
                return Path(env_value)
            break

    # 检查旧版 MASSIVENUS_ 前缀环境变量（向后兼容）
    for env_name, config_name in _LEGACY_ENV_MAPPING.items():
        if config_name == name:
            env_value = os.environ.get(env_name)
            if env_value:
                return Path(env_value)
            break

    defaults = _get_default_configs()
    if name in defaults:
        return defaults[name]

    raise KeyError(f"Unknown configuration key: {name}")


def get_config() -> Dict[str, Path]:
    """
    Get all current configuration values.

    Returns:
        Dictionary of all configuration keys and their current values
    """
    defaults = _get_default_configs()
    result = dict(defaults)

    # 先检查旧版 MASSIVENUS_ 前缀（低优先级）
    for env_name, config_name in _LEGACY_ENV_MAPPING.items():
        env_value = os.environ.get(env_name)
        if env_value:
            result[config_name] = Path(env_value)

    # 再检查新版 VoidAnalysis_ 前缀（高优先级，覆盖旧版）
    for env_name, config_name in _ENV_MAPPING.items():
        env_value = os.environ.get(env_name)
        if env_value:
            result[config_name] = Path(env_value)

    result.update(_config)

    return result


BASE_DIR = property(lambda self: get_path('BASE_DIR'))
RESULT_DIR = property(lambda self: get_path('RESULT_DIR'))
DATA_DIR = property(lambda self: get_path('DATA_DIR'))
TOOLS_DIR = property(lambda self: get_path('TOOLS_DIR'))
VAST_PATH = property(lambda self: get_path('VAST_PATH'))
VIDE_PATH = property(lambda self: get_path('VIDE_PATH'))
VENV_PYTHON = property(lambda self: get_path('VENV_PYTHON'))
HALO_CATALOG_DIR = property(lambda self: get_path('HALO_CATALOG_DIR'))
CUBE_DATA_DIR = property(lambda self: get_path('CUBE_DATA_DIR'))


__all__ = [
    'init_config',
    'get_path',
    'get_config',
    'BASE_DIR',
    'RESULT_DIR',
    'DATA_DIR',
    'TOOLS_DIR',
    'VAST_PATH',
    'VIDE_PATH',
    'VENV_PYTHON',
    'HALO_CATALOG_DIR',
    'CUBE_DATA_DIR',
]
