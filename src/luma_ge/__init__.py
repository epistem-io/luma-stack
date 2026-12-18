"""
Luma Geospatial Engine - Earth Observation Data Processing Package

A comprehensive package for processing and analyzing Earth observation data
using Google Earth Engine and other remote sensing tools.
"""

from .ee_config import (
    initialize_earth_engine, 
    ensure_ee_initialized, 
    is_ee_initialized,
    initialize_with_service_account,
    authenticate_manually,
    get_auth_status,
    print_auth_instructions,
    setup_earth_engine,
    reset_ee_initialization
)
import os
import warnings

# Do not automatically initialize Earth Engine at import time
# Users should call setup_earth_engine() or ensure_ee_initialized() when needed

# Check for service account file in environment or common locations
def _find_service_account_file():
    """Look for service account file in common locations."""
    import logging
    _log = logging.getLogger(__name__)

    # Check for Base64 encoded service account JSON first (most robust)
    service_account_b64 = os.environ.get('GOOGLE_SERVICE_ACCOUNT_JSON_B64')
    if service_account_b64:
        import tempfile
        import json
        import base64
        try:
            raw_json = base64.b64decode(service_account_b64).decode('utf-8')
            service_account_info = json.loads(raw_json)
            temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False)
            json.dump(service_account_info, temp_file, indent=2)
            temp_file.close()
            return temp_file.name
        except Exception as e:
            _log.warning(f"Failed to decode GOOGLE_SERVICE_ACCOUNT_JSON_B64: {e}")

    # Check if service account JSON is provided as environment variable content
    service_account_json = os.environ.get('GOOGLE_SERVICE_ACCOUNT_JSON')
    if service_account_json:
        import tempfile
        import json
        try:
            service_account_info = json.loads(service_account_json)
            temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False)
            json.dump(service_account_info, temp_file, indent=2)
            temp_file.close()
            return temp_file.name
        except json.JSONDecodeError as e:
            _log.warning(
                f"GOOGLE_SERVICE_ACCOUNT_JSON is not valid JSON: {e}. "
                "Use GOOGLE_SERVICE_ACCOUNT_JSON_B64 for robust handling."
            )

    # Check environment variable for file path
    env_file = os.environ.get('GOOGLE_APPLICATION_CREDENTIALS')
    if env_file and os.path.exists(env_file):
        return env_file

    # Check auth/ directory (project-specific location)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    for auth_dir in [os.path.join(project_root, 'auth'), 'auth', '/home/user/app/auth']:
        if os.path.exists(auth_dir):
            for file in os.listdir(auth_dir):
                if file.endswith('.json'):
                    auth_file = os.path.join(auth_dir, file)
                    if os.path.exists(auth_file):
                        return auth_file

    # Check common file names in current directory
    for name in ['service-account.json', 'gee-service-account.json',
                 'earth-engine-service-account.json', 'credentials.json']:
        if os.path.exists(name):
            return name

    return None


def auto_initialize():
    """Attempt automatic initialization with fallback options."""
    try:
        service_account_file = _find_service_account_file()
        if service_account_file:
            if setup_earth_engine(service_account_file=service_account_file):
                return True

        if setup_earth_engine():
            return True

        return False

    except Exception as e:
        warnings.warn(
            f"Could not automatically initialize Earth Engine: {e}. "
            "You may need to authenticate manually. Use print_auth_instructions() for help.",
            UserWarning
        )
        return False

__version__ = "0.1.0"
__author__ = "Luma Developer Team"

_LAZY_EXPORTS = {
    'lulc_comparison': ('comparison', 'lulc_comparison'),
    'src_info': ('comparison', 'src_info'),
    'read_map': ('comparison', 'read_map'),
    'build_grid': ('comparison', 'build_grid'),
    'validate_and_align': ('comparison', 'validate_and_align'),
    'run_crosstab': ('comparison', 'run_crosstab'),
    'plot_gain_loss': ('comparison', 'plot_gain_loss'),
    'plot_change_map': ('comparison', 'plot_change_map'),
    'plot_class_map': ('comparison', 'plot_class_map'),
    'export_map_raster': ('comparison', 'export_map_raster'),
    'plot_top_changes': ('comparison', 'plot_top_changes'),
    'compute_area_timeseries': ('comparison', 'compute_area_timeseries'),
    'save_outputs': ('comparison', 'save_outputs'),
    'BRDF_Correction': ('imagery_correction', 'BRDF_Correction'),
    'Topographic_Correction': ('imagery_correction', 'Topographic_Correction'),
    'PIF_Normalization': ('imagery_correction', 'PIF_Normalization'),
    'PeriodConfig': ('multitemporal', 'PeriodConfig'),
    'MultitemporalAnalysis': ('multitemporal', 'MultitemporalAnalysis'),
    'compute_multitemporal_predictors': ('multitemporal', 'compute_multitemporal_predictors'),
    'consistency_analysis': ('post_classification', 'consistency_analysis'),
    'compute_log_loss_from_arrays': ('classification', 'compute_log_loss_from_arrays'),
    'LandTrendr_fit': ('temporal_segmentation', 'LandTrendr_fit'),
}


def __getattr__(name):
    import importlib

    if name == "comparison":
        return importlib.import_module(".comparison", __name__)
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(f".{mod_name}", __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Make key functions available at package level
__all__ = [
    'initialize_earth_engine',
    'ensure_ee_initialized',
    'is_ee_initialized',
    'initialize_with_service_account',
    'authenticate_manually',
    'get_auth_status',
    'print_auth_instructions',
    'setup_earth_engine',
    'reset_ee_initialization',
    'auto_initialize',
    *_LAZY_EXPORTS,
]
