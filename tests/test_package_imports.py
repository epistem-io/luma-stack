"""Check the public API in fresh interpreters, independent of test order."""

import subprocess
import sys
import textwrap


def run_python(source):
    subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)], check=True)


def test_auth_import_skips_spatial_dependencies():
    run_python("""
        import sys
        from luma_ge import setup_earth_engine, is_ee_initialized

        assert callable(setup_earth_engine)
        assert not is_ee_initialized()
        heavy = {"luma_ge.comparison", "rasterio", "geopandas", "matplotlib", "geemap"}
        assert not heavy.intersection(sys.modules), heavy.intersection(sys.modules)
    """)


def test_comparison_module_and_public_aliases():
    run_python("""
        import luma_ge

        comparison = luma_ge.comparison
        from luma_ge import lulc_comparison, run_crosstab

        assert lulc_comparison is comparison.lulc_comparison
        assert run_crosstab is comparison.run_crosstab
        assert luma_ge.comparison is comparison
    """)


def test_public_exports_remain_available():
    run_python("""
        import luma_ge
        from luma_ge import *

        expected = set('''
            initialize_earth_engine ensure_ee_initialized is_ee_initialized
            initialize_with_service_account authenticate_manually get_auth_status
            print_auth_instructions setup_earth_engine reset_ee_initialization
            auto_initialize lulc_comparison src_info read_map build_grid
            validate_and_align run_crosstab plot_gain_loss plot_change_map
            plot_class_map export_map_raster plot_top_changes compute_area_timeseries
            save_outputs BRDF_Correction Topographic_Correction PIF_Normalization
            PeriodConfig MultitemporalAnalysis compute_multitemporal_predictors
            consistency_analysis compute_log_loss_from_arrays LandTrendr_fit
        '''.split())
        assert expected <= set(luma_ge.__all__)
        for name in expected:
            assert globals()[name] is getattr(luma_ge, name)
        assert not luma_ge.is_ee_initialized()
    """)
