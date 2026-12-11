"""
Imagery Correction Module

Pre-processing corrections applied to satellite imagery after acquisition
and cloud masking, before compositing. Includes:

- Topographic correction (SCSc method)
- BRDF normalisation for cross-sensor harmonisation
- Pseudo-Invariant Feature (PIF) radiometric normalisation

Source for SCSc & BRDF: Poortinga et al. (2018) https://doi.org/10.3390/rs11070831
Source for PIF normalization:  https://developers.google.com/earth-engine/tutorials/community/pseudo-invariant-feature-matching
"""

import math
import logging
import ee
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from .ee_config import ensure_ee_initialized

#IMAGERY CORRECTION MODULES
logger = logging.getLogger(__name__)

#core methods for topographic correction
class Topographic_Correction:
    """
    Topographic correction for satellite imagery using the SCSc (Sun-Canopy-Sensor
    with c-correction) method. Corrects for differential illumination caused by terrain by comparing the
    measured radiance at each pixel to the radiance that would be measured on
    a flat, horizontal surface under the same solar illumination.

    The workflow for a single image is:
    1. ``compute_illumination_condition()``  — append IC, cosZ, cosS, slope bands
    2. ``apply_scsc_correction()``           — apply per-band SCSc formula
    3. ``correct_image()``                   — convenience wrapper for steps 1 + 2
    4. ``correct_collection()``              — map correction across an ee.ImageCollection

    Notes
    -----
    - Correction is only applied to pixels on slopes >= 5 deg with positive IC values.
      Flat / negative-IC pixels are filled with the original (uncorrected) values so
      the output always has full spatial coverage.
    - The ``scale`` parameter must match the native resolution of the input imagery:
      ``30`` for Landsat, ``10`` for Sentinel-2.
    - Bands that are not in ``band_list`` (e.g. thermal, QA) are passed through
      unchanged.

    Example
    -------
    >>> tc = Topographic_Correction()
    >>> # Correct a single image (Landsat, 30 m) — uses NASADEM by default
    >>> corrected_img = tc.correct_image(image, scale=30)
    >>> # Override with a custom DEM
    >>> custom_dem = ee.Image('JAXA/ALOS/AW3D30/V3_2').select('DSM')
    >>> corrected_img = tc.correct_image(image, dem=custom_dem, scale=30)
    >>> # Correct an entire collection (Sentinel-2, 10 m)
    >>> corrected_col = tc.correct_collection(collection, scale=10)
    """

    # Use NASADEM as default option
    # Override by passing dem= to any method when a higher-resolution or
    # region-specific DEM is available (e.g. ALOS World 3D, a custom asset).
    DEFAULT_DEM_ASSET: str = 'NASA/NASADEM_HGT/001'
    DEFAULT_DEM_BAND: str  = 'elevation'

    # Bands that receive topographic correction.
    # Landsat 4-9 SR and Sentinel-2 share these standardised names
    DEFAULT_OPTICAL_BANDS: List[str] = ['BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2']
    S2_OPTICAL_BANDS: List[str] = ['BLUE', 'GREEN', 'RED', 'RED_EDGE1', 'RED_EDGE2','RED_EDGE3', 'NIR', 'RED_EDGE4', 'SWIR1', 'SWIR2']

    def __init__(self, log_level: int = logging.INFO) -> None:
        """
        Initialise Topographic_Correction and ensure Earth Engine is ready.

        Parameters
        ----------
        log_level : int, optional
            Logging verbosity level (default: ``logging.INFO``).
        """
        ensure_ee_initialized()
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.setLevel(log_level)
        self.logger.info("Topographic_Correction initialized.")

    # ------------------------------------------------------------------
    # Step 1: Define Illumination condition
    def compute_illumination_condition(
        self,
        image: ee.Image,
        dem: Optional[ee.Image] = None,
        buffer_m: int = 10_000,
    ) -> ee.Image:
        """
        Compute the illumination condition (IC) and append it to the image.

        The IC represents the cosine of the angle between the solar illumination
        vector and the terrain surface normal. It is computed as:

            IC = cos(Z)*cos(S) + sin(Z)*sin(S)*cos(phi_sun - phi_aspect)

        where Z is the solar zenith, S is the terrain slope, and phi denotes azimuths.

        Parameters
        ----------
        image : ee.Image
            Single image carrying solar-angle properties (in degrees).
            Landsat Collection-2: ``'SUN_ELEVATION'`` (converted via 90 - SUN_ELEVATION) / ``'SUN_AZIMUTH'``.
            Landsat Collection-1: ``'SOLAR_ZENITH_ANGLE'`` / ``'SOLAR_AZIMUTH_ANGLE'``.
            Sentinel-2: ``'MEAN_SOLAR_ZENITH_ANGLE'`` / ``'MEAN_SOLAR_AZIMUTH_ANGLE'``.
            All naming conventions are resolved automatically.
        dem : ee.Image, optional
            Defaults to ``NASA/NASADEM_HGT/001`` (30 m global).
            Override with a higher-resolution or region-specific DEM when needed.
        buffer_m : int, optional
            Buffer in metres applied to the image geometry before clipping
            terrain layers. Prevents edge artefacts. Default: ``10 000``.

        Returns
        -------
        ee.Image
            Original image with four additional bands appended:
            ``'IC'``, ``'cosZ'``, ``'cosS'``, ``'slope'`` (slope in degrees).
        """
        try:
            if dem is None:
                dem = ee.Image(self.DEFAULT_DEM_ASSET).select(self.DEFAULT_DEM_BAND)
            buffer_geom = image.geometry().buffer(buffer_m, 100)

            prop_names = image.propertyNames()
            sun_elev = ee.Number(
                ee.List([image.get('SUN_ELEVATION'), 0]).reduce(ee.Reducer.firstNonNull())
            )
            sz_from_elev = ee.Number(90).subtract(sun_elev)
            sz_direct = ee.List([
                image.get('MEAN_SOLAR_ZENITH_ANGLE'),
                image.get('SOLAR_ZENITH_ANGLE'),
            ]).reduce(ee.Reducer.firstNonNull())

            sz_deg = ee.Number(
                ee.Algorithms.If(
                    prop_names.contains('SUN_ELEVATION'),
                    sz_from_elev,
                    sz_direct,
                )
            )
            sa_deg = ee.Number(
                ee.List([
                    image.get('MEAN_SOLAR_AZIMUTH_ANGLE'),
                    image.get('SUN_AZIMUTH'),
                    image.get('SOLAR_AZIMUTH_ANGLE'),
                ]).reduce(ee.Reducer.firstNonNull())
            )
            sz_rad = (
                ee.Image.constant(sz_deg.multiply(math.pi / 180))
                .clip(buffer_geom)
            )
            sa_rad = (
                ee.Image.constant(sa_deg.multiply(math.pi / 180))
                .clip(buffer_geom)
            )

            # --- Terrain layers ----------------------------------------------
            slp_deg = ee.Terrain.slope(dem).clip(buffer_geom)
            slp_rad = slp_deg.multiply(math.pi / 180)
            asp_rad = ee.Terrain.aspect(dem).multiply(math.pi / 180).clip(buffer_geom)

            # --- IC components -----------------------------------------------
            cos_z = sz_rad.cos()
            cos_s = slp_rad.cos()
            sin_z = sz_rad.sin()
            sin_s = slp_rad.sin()

            slope_term  = cos_z.multiply(cos_s)
            aspect_term = sin_z.multiply(sin_s).multiply(sa_rad.subtract(asp_rad).cos())
            ic = slope_term.add(aspect_term).rename('IC')

            return ee.Image(
                image
                .addBands(ic)
                .addBands(cos_z.rename('cosZ'))
                .addBands(cos_s.rename('cosS'))
                .addBands(slp_deg.rename('slope'))
            )

        except ee.EEException as e:
            self.logger.error(f"EEException in compute_illumination_condition: {e}")
            raise
        except Exception as e:
            self.logger.error(f"Unexpected error in compute_illumination_condition: {e}")
            raise

    # ------------------------------------------------------------------
    # Step 2: Applied SCSc correction
    def apply_scsc_correction(
        self,
        image: ee.Image,
        scale: int = 30,
        band_list: Optional[List[str]] = None,
        slope_threshold: float = 5.0,
        max_pixels: int = 1_000_000_000,
        tile_scale: int = 4,
    ) -> ee.Image:
        """
        Apply the SCSc topographic correction to an image that already carries
        the IC, cosZ, cosS, and slope bands (output of ``compute_illumination_condition``).
        """
        if band_list is None:
            band_list = self.DEFAULT_OPTICAL_BANDS

        try:
            mask = (
                image.select('slope').gte(slope_threshold)
                .And(image.select('IC').gte(0))
                .And(image.select('NIR').gt(0))
            )
            img_masked = ee.Image(image.updateMask(mask))

            reg_geometry = ee.Geometry(image.geometry().buffer(-100, 10))

            reg_scale = max(scale * 10, 300)
            reg_input = (
                ee.Image.constant(1).rename('constant')
                .addBands(img_masked.select(['IC'] + band_list))
                .updateMask(mask)
            )
            lr = reg_input.reduceRegion(
                reducer    = ee.Reducer.linearRegression(numX=2, numY=len(band_list)),
                geometry   = reg_geometry,
                scale      = reg_scale,
                maxPixels  = max_pixels,
                bestEffort = True,
                tileScale  = tile_scale,
            )

            default_coeffs = ee.Array([[0.0] * len(band_list), [1.0] * len(band_list)])
            coeffs = ee.Array(
                ee.List([lr.get('coefficients'), default_coeffs]).reduce(ee.Reducer.firstNonNull())
            )
            coeffs = ee.Array(
                ee.Algorithms.If(coeffs.length().get([0]).eq(2), coeffs, default_coeffs)
            )

            b_arr  = coeffs.slice(0, 0, 1).project([1])
            a_arr  = coeffs.slice(0, 1, 2).project([1])
            a_safe = a_arr.add(a_arr.eq(0))
            c_arr  = b_arr.divide(a_safe).multiply(a_arr.neq(0))

            c_img = ee.Image.cat([
                ee.Image.constant(c_arr.get([i])).rename(b)
                for i, b in enumerate(band_list)
            ])

            bands_img = img_masked.select(band_list)
            cos_sz    = img_masked.select('cosS').multiply(img_masked.select('cosZ'))
            ic_img    = img_masked.select('IC')

            corrected_bands = (
                bands_img.multiply(cos_sz.add(c_img))
                .divide(ic_img.add(c_img))
                .rename(band_list)
            )

            corrected_filled = corrected_bands.unmask(image.select(band_list))

            orig_bands = image.bandNames().removeAll(ee.List(['IC', 'cosZ', 'cosS', 'slope']))
            return ee.Image(
                image
                .addBands(corrected_filled, band_list, True)
                .select(orig_bands)
            )

        except ee.EEException as e:
            self.logger.error(f"EEException in apply_scsc_correction: {e}")
            raise
        except Exception as e:
            self.logger.error(f"Unexpected error in apply_scsc_correction: {e}")
            raise

    # -----------------------------------------------------------------
    # Step 3: Single-image convenience wrapper
    def correct_image(
        self,
        image: ee.Image,
        dem: Optional[ee.Image] = None,
        scale: int = 30,
        band_list: Optional[List[str]] = None,
        slope_threshold: float = 5.0,
        buffer_m: int = 10_000,
        verbose: bool = True,
    ) -> ee.Image:
        """
        Apply SCSc topographic correction to a single image in one call.
        """
        if band_list is None:
            band_list = self.DEFAULT_OPTICAL_BANDS

        if verbose:
            self.logger.info(
                f"Applying SCSc topographic correction "
                f"(scale={scale}m, slope_threshold={slope_threshold} deg)"
            )
            if scale == 30:
                self.logger.info(
                    "Note: scale=30m (Landsat default). "
                    "Pass scale=10 for Sentinel-2 imagery."
                )

        img_with_ic = self.compute_illumination_condition(image, dem, buffer_m=buffer_m)
        corrected   = self.apply_scsc_correction(
            img_with_ic,
            scale           = scale,
            band_list       = band_list,
            slope_threshold = slope_threshold,
        )

        if verbose:
            self.logger.info("SCSc correction applied to single image.")

        return ee.Image(image.addBands(corrected.select(band_list), band_list, True))

    # ------------------------------------------------------------------
    # Step 4: Collection-level wrapper
    def correct_collection(
        self,
        collection: ee.ImageCollection,
        dem: Optional[ee.Image] = None,
        scale: int = 30,
        band_list: Optional[List[str]] = None,
        slope_threshold: float = 5.0,
        buffer_m: int = 10_000,
        verbose: bool = True,
    ) -> ee.ImageCollection:
        """
        Apply SCSc topographic correction to every image in a collection.
        """
        if band_list is None:
            band_list = self.DEFAULT_OPTICAL_BANDS

        if dem is None:
            dem = ee.Image(self.DEFAULT_DEM_ASSET).select(self.DEFAULT_DEM_BAND)
            if verbose:
                self.logger.info(f"Using default DEM: {self.DEFAULT_DEM_ASSET} (band: {self.DEFAULT_DEM_BAND})")
        if verbose:
            self.logger.info(
                f"Applying SCSc topographic correction to collection "
                f"(scale={scale}m, slope_threshold={slope_threshold} deg)"
            )
            if scale == 30:
                self.logger.info(
                    "Note: scale=30m (Landsat default). "
                    "Pass scale=10 for Sentinel-2 imagery."
                )

        def _correct(img: ee.Image) -> ee.Image:
            img_with_ic = self.compute_illumination_condition(img, dem, buffer_m=buffer_m)
            corrected = self.apply_scsc_correction(
                img_with_ic,
                scale           = scale,
                band_list       = band_list,
                slope_threshold = slope_threshold,
            )
            return ee.Image(img.addBands(corrected.select(band_list), band_list, True))

        corrected = collection.map(_correct)

        if verbose:
            self.logger.info("SCSc correction mapped over collection.")

        return corrected

#core methods for Radiometric normalization using BRDF
class BRDF_Correction:
    """
    Bidirectional Reflectance Distribution Function (BRDF) c-factor normalisation
    for Landsat (4–9) and Sentinel-2 surface reflectance imagery.
    Implements the MODIS RossThick–LiSparse-Reciprocal (RTLSR) c-factor method of
    Roy et al. (2016b, 2017) and Lucht et al. (2000) to normalise surface reflectance
    to Nadir BRDF-Adjusted Reflectance (NBAR):

        rho_NBAR = rho_obs * (pred0 / pred)
        pred     = f_iso + f_vol * K_vol + f_geo * K_geo

    where ``K_vol`` is the Ross-Thick volumetric kernel and ``K_geo`` is the
    Li-Sparse-Reciprocal geometric kernel (``h/b = 2``, ``b/r = 1``).

    Implementation Reference
    ----------
    - Poortinga, A. et al. (2019). Mapping plantations in Myanmar by fusing Landsat-8,
      Sentinel-2 and Sentinel-1 data along with systematic error quantification.
      *Remote Sensing*, 11(7), 831. https://doi.org/10.3390/rs11070831 (B8A / RED_EDGE4 parameters).
    """
    # Default satellite half-swath view zenith angles (degrees)
    MAX_SATELLITE_ZENITH: float = 7.5        # Landsat 4-9 (TM/ETM+/OLI)
    S2_MAX_SATELLITE_ZENITH: float = 10.3    # Sentinel-2 MSI
    # Li-Sparse-Reciprocal crown geometry ratios (Lucht et al., 2000; Roy et al., 2016)
    LI_HB: float = 2.0
    LI_BR: float = 1.0
    # Clamp zenith angles slightly below pi/2 to avoid sec/tan singularities near horizon
    _MAX_ZENITH_RAD: float = 1.55

    DEFAULT_OPTICAL_BANDS: List[str] = [
        'BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2'
    ]
    S2_OPTICAL_BANDS: List[str] = [
        'BLUE', 'GREEN', 'RED', 'RED_EDGE1', 'RED_EDGE2',
        'RED_EDGE3', 'NIR', 'RED_EDGE4', 'SWIR1', 'SWIR2'
    ]
    #Fixed global MODIS RTLSR parameters (f_iso, f_geo, f_vol)
    #check references for clarification:
    #table 5 https://doi.org/10.1016/j.rse.2016.01.023 (landsat)
    #table 3 https://doi.org/10.3390/rs9121325 (Sentinel 2 red edge 1-3)
    BAND_COEFFICIENTS: Dict[str, Dict[str, float]] = {
        'BLUE':      {'f_iso': 0.0774, 'f_geo': 0.0079, 'f_vol': 0.0372},
        'GREEN':     {'f_iso': 0.1306, 'f_geo': 0.0178, 'f_vol': 0.0580},
        'RED':       {'f_iso': 0.1690, 'f_geo': 0.0227, 'f_vol': 0.0574},
        'RED_EDGE1': {'f_iso': 0.2085, 'f_geo': 0.0256, 'f_vol': 0.0845},
        'RED_EDGE2': {'f_iso': 0.2316, 'f_geo': 0.0273, 'f_vol': 0.1003},
        'RED_EDGE3': {'f_iso': 0.2599, 'f_geo': 0.0294, 'f_vol': 0.1197},
        'NIR':       {'f_iso': 0.3093, 'f_geo': 0.0330, 'f_vol': 0.1535},
        'RED_EDGE4': {'f_iso': 0.2907, 'f_geo': 0.0410, 'f_vol': 0.1611},
        'SWIR1':     {'f_iso': 0.3430, 'f_geo': 0.0453, 'f_vol': 0.1154},
        'SWIR2':     {'f_iso': 0.2658, 'f_geo': 0.0387, 'f_vol': 0.0639},
    }

    def __init__(self, log_level: int = logging.INFO) -> None:
        """
        Initialise BRDF_Correction and ensure Earth Engine is ready.

        Parameters
        ----------
        log_level : int, optional
            Logging verbosity level (default: ``logging.INFO``).
        """
        ensure_ee_initialized()
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.setLevel(log_level)
        self.logger.info("BRDF_Correction initialized.")

    # ------------------------------------------------------------------
    # Internal server-side geometry helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _coord_x(point: Any) -> ee.Number:
        return ee.Number(ee.List(point).get(0))

    @staticmethod
    def _coord_y(point: Any) -> ee.Number:
        return ee.Number(ee.List(point).get(1))

    @classmethod
    def _find_corners(cls, geometry: ee.Geometry) -> Dict[str, ee.List]:
        """
        Extract the 4 actual scene corners (``upper_left``, ``upper_right``,
        ``lower_right``, ``lower_left``) from ``geometry`` by matching vertices of
        the scene convex hull against the 4 bounding-box corners.

        Works cleanly for both tilted Landsat orbital parallelograms and
        axis-aligned Sentinel-2 MGRS tiles without colliding vertices.
        """
        hull = geometry.convexHull(1000)
        coords = ee.List(hull.coordinates().get(0))
        bounds = ee.List(geometry.bounds(1000).coordinates().get(0))

        # bounds outer ring order in GEE: 0=SW, 1=SE, 2=NE, 3=NW
        box_sw = ee.List(bounds.get(0))
        box_se = ee.List(bounds.get(1))
        box_ne = ee.List(bounds.get(2))
        box_nw = ee.List(bounds.get(3))

        def _closest_vertex(target: ee.List) -> ee.List:
            tx = cls._coord_x(target)
            ty = cls._coord_y(target)

            def _sq_dist(pt: Any) -> ee.Number:
                dx = cls._coord_x(pt).subtract(tx)
                dy = cls._coord_y(pt).subtract(ty)
                return dx.multiply(dx).add(dy.multiply(dy))

            dists = coords.map(_sq_dist)
            min_d = dists.reduce(ee.Reducer.min())
            return ee.List(coords.get(dists.indexOf(min_d)))

        return {
            'lower_left':  _closest_vertex(box_sw),
            'lower_right': _closest_vertex(box_se),
            'upper_right': _closest_vertex(box_ne),
            'upper_left':  _closest_vertex(box_nw),
        }

    # ------------------------------------------------------------------
    # Step 1: Solar geometry (per-pixel observed + target HLS sunZenOut)
    def compute_sun_angles(
        self,
        date: ee.Date,
        lon_lat: Optional[ee.Image] = None,
    ) -> Tuple[ee.Image, ee.Image]:
        """
        Compute per-pixel solar azimuth and solar zenith angles (in radians)
        from the scene acquisition timestamp and pixel coordinates.

        Parameters
        ----------
        date : ee.Date
            Acquisition timestamp of the image (``image.date()``).
        lon_lat : ee.Image, optional
            Pre-built ``ee.Image.pixelLonLat()`` image (reused to avoid
            redundant graph nodes).

        Returns
        -------
        tuple of (ee.Image, ee.Image)
            ``(sunAz, sunZen)`` in radians with band names ``'sunAz'`` and ``'sunZen'``.
        """
        deg2rad = math.pi / 180.0
        two_pi = 2.0 * math.pi

        if lon_lat is None:
            lon_lat = ee.Image.pixelLonLat()

        lat_rad = lon_lat.select('latitude').multiply(deg2rad)
        long_deg = lon_lat.select('longitude')

        jdp = ee.Number(date.getFraction('year'))
        hour_gmt = ee.Number(date.getRelative('second', 'day')).divide(3600.0)
        jdpr = jdp.multiply(two_pi)
        jdpr2 = jdpr.multiply(2.0)
        jdpr3 = jdpr.multiply(3.0)

        # Spencer (1971) equation of time & solar declination (per-scene scalars)
        local_solar_diff_min = (
            ee.Number(0.000075)
            .add(ee.Number(0.001868).multiply(jdpr.cos()))
            .subtract(ee.Number(0.032077).multiply(jdpr.sin()))
            .subtract(ee.Number(0.014615).multiply(jdpr2.cos()))
            .subtract(ee.Number(0.040849).multiply(jdpr2.sin()))
            .multiply(720.0 / math.pi)
        )
        delta = (
            ee.Number(0.006918)
            .subtract(ee.Number(0.399912).multiply(jdpr.cos()))
            .add(ee.Number(0.070257).multiply(jdpr.sin()))
            .subtract(ee.Number(0.006758).multiply(jdpr2.cos()))
            .add(ee.Number(0.000907).multiply(jdpr2.sin()))
            .subtract(ee.Number(0.002697).multiply(jdpr3.cos()))
            .add(ee.Number(0.001480).multiply(jdpr3.sin()))
        )

        # True solar time (hours) and hour angle (radians)
        time_offset_hr = hour_gmt.add(local_solar_diff_min.divide(60.0)).subtract(12.0)
        ah = long_deg.divide(15.0).add(time_offset_hr).multiply(15.0 * deg2rad)

        sin_lat = lat_rad.sin()
        cos_lat = lat_rad.cos()
        sin_delta = ee.Image.constant(delta.sin())
        cos_delta = ee.Image.constant(delta.cos())
        cos_ah = ah.cos()

        cos_sun_zen = sin_lat.multiply(sin_delta).add(cos_lat.multiply(cos_ah).multiply(cos_delta)).clamp(-1.0, 1.0)
        sun_zen = cos_sun_zen.acos().clamp(0.0, self._MAX_ZENITH_RAD).rename('sunZen')
        sin_sun_zen = sun_zen.sin().max(1e-6)

        # Solar azimuth (clockwise from North, [0, 2*pi]) via GEE atan2(x, y) -> atan2(y, x)
        sin_az_sw = ah.sin().multiply(cos_delta).divide(sin_sun_zen).clamp(-1.0, 1.0)
        cos_az_sw = (
            cos_lat.multiply(-1.0).multiply(sin_delta)
            .add(sin_lat.multiply(cos_delta).multiply(cos_ah))
            .divide(sin_sun_zen)
        )
        # Note: ee.Image.atan2 takes (x=receiver, y=arg)
        sun_az_sw = cos_az_sw.atan2(sin_az_sw)
        sun_az = sun_az_sw.add(math.pi).add(two_pi).mod(two_pi).rename('sunAz')
        return sun_az, sun_zen

    @staticmethod
    def compute_sun_zen_out(geometry: ee.Geometry) -> ee.Number:
        """
        Compute the NASA HLS (Claverie et al., 2018; HLS Product User Guide)
        date-independent target solar zenith angle (in radians) as a 6th-order
        polynomial of scene center latitude in **degrees** (``coordinates().get(1)``).

        Parameters
        ----------
        geometry : ee.Geometry
            Scene footprint geometry.

        Returns
        -------
        ee.Number
            Target solar zenith angle in radians (per-scene scalar).
        """
        # GeoJSON coordinates are [lon, lat]; index 1 is latitude in degrees
        lat = ee.Number(geometry.bounds(1000).centroid(1000).coordinates().get(1))
        # Horner's method for 6th-order polynomial in degrees
        deg = (
            ee.Number(6.15e-11).multiply(lat)
            .add(-1.95e-9).multiply(lat)
            .add(-9.48e-7).multiply(lat)
            .add(2.40e-5).multiply(lat)
            .add(0.01187).multiply(lat)
            .add(-0.1272).multiply(lat)
            .add(31.0076)
        )
        return deg.multiply(math.pi / 180.0).max(0.0).min(1.55)

    # ------------------------------------------------------------------
    # Step 2: Sensor view geometry
    def compute_view_angles(
        self,
        geometry: ee.Geometry,
        max_satellite_zenith: Optional[float] = None,
        lon_lat: Optional[ee.Image] = None,
    ) -> Tuple[ee.Image, ee.Image]:
        """
        Compute per-pixel unsigned sensor view zenith (``viewZen >= 0``) and
        sensor view azimuth (``viewAz``, pointing from ground pixel toward the
        satellite) in radians using analytical cosine-latitude weighted
        point-to-line distances to the scene's left and right swath edges.

        Eliminates ``ee.FeatureCollection.distance(1e6)`` rasterisation for
        10x–50x lower EECU cost and avoids axis-aligned slope singularities via
        ``atan2``.

        Parameters
        ----------
        geometry : ee.Geometry
            Scene footprint geometry (``image.geometry()``).
        max_satellite_zenith : float, optional
            Half-swath maximum view zenith angle in degrees. Defaults to
            ``MAX_SATELLITE_ZENITH`` (``7.5`` deg for Landsat; use ``10.3``
            for Sentinel-2).
        lon_lat : ee.Image, optional
            Pre-built ``ee.Image.pixelLonLat()`` image.

        Returns
        -------
        tuple of (ee.Image, ee.Image)
            ``(viewAz, viewZen)`` in radians with band names ``'viewAz'`` and ``'viewZen'``.
        """
        max_zen_deg = (
            float(max_satellite_zenith)
            if max_satellite_zenith is not None
            else self.MAX_SATELLITE_ZENITH
        )
        deg2rad = math.pi / 180.0
        two_pi = 2.0 * math.pi

        if lon_lat is None:
            lon_lat = ee.Image.pixelLonLat()

        corners = self._find_corners(geometry)
        ul = corners['upper_left']
        ur = corners['upper_right']
        lr = corners['lower_right']
        ll = corners['lower_left']

        center_lat_deg = ee.Number(geometry.bounds(1000).centroid(1000).coordinates().get(1))
        cos_lat = center_lat_deg.multiply(deg2rad).cos().max(1e-4)

        # Orbit track vector from upper midpoint to lower midpoint (metric-scaled lon)
        uc_x = self._coord_x(ul).add(self._coord_x(ur)).multiply(0.5)
        uc_y = self._coord_y(ul).add(self._coord_y(ur)).multiply(0.5)
        lc_x = self._coord_x(ll).add(self._coord_x(lr)).multiply(0.5)
        lc_y = self._coord_y(ll).add(self._coord_y(lr)).multiply(0.5)

        dx_track = lc_x.subtract(uc_x).multiply(cos_lat)
        dy_track = lc_y.subtract(uc_y)

        # Cross-track azimuth pointing Eastward (from West edge toward nadir centerline).
        # Compass azimuth of (east=-dy_track, north=dx_track) is math.atan2(east, north);
        # in GEE ee.Number.atan2 takes (x=receiver, y=arg) -> dx_track.atan2(-dy_track).
        az_east = dx_track.atan2(dy_track.multiply(-1.0))

        # Analytical perpendicular distance from each pixel to left (West) and right (East) edges
        u_img = lon_lat.select('longitude').multiply(cos_lat)
        v_img = lon_lat.select('latitude')

        def _perp_dist(p1: ee.List, p2: ee.List) -> ee.Image:
            u1 = self._coord_x(p1).multiply(cos_lat)
            v1 = self._coord_y(p1)
            u2 = self._coord_x(p2).multiply(cos_lat)
            v2 = self._coord_y(p2)
            du = u2.subtract(u1)
            dv = v2.subtract(v1)
            norm = du.multiply(du).add(dv.multiply(dv)).sqrt().max(1e-9)
            return (
                u_img.subtract(u1).multiply(dv)
                .subtract(v_img.subtract(v1).multiply(du))
                .abs()
                .divide(norm)
            )

        left_dist = _perp_dist(ul, ll)
        right_dist = _perp_dist(ur, lr)
        denom = right_dist.add(left_dist).max(1e-9)

        # Signed view zenith: +max_zen at West edge (satellite to East), -max_zen at East edge
        signed_zen_deg = (
            right_dist.multiply(2.0 * max_zen_deg)
            .divide(denom)
            .subtract(max_zen_deg)
            .clamp(-max_zen_deg, max_zen_deg)
        )

        # Convert to unsigned viewZen >= 0 and flip viewAz by 180 deg on the East half
        view_zen = signed_zen_deg.abs().multiply(deg2rad).rename('viewZen')
        az_flip = signed_zen_deg.lt(0).multiply(math.pi)
        view_az = ee.Image.constant(az_east).add(az_flip).add(two_pi).mod(two_pi).rename('viewAz')
        return view_az, view_zen

    # ------------------------------------------------------------------
    # Step 3: Ross-Thick (K_vol) & Li-Sparse-Reciprocal (K_geo) kernels
    def compute_kvol(
        self,
        sun_zen: ee.Image,
        view_zen: ee.Image,
        rel_az: ee.Image,
    ) -> ee.Image:
        """
        Compute the Ross-Thick volumetric scattering kernel (Lucht et al., 2000, Eq. 38).

        Parameters
        ----------
        sun_zen, view_zen, rel_az : ee.Image
            Solar zenith, unsigned view zenith, and relative azimuth (``sunAz - viewAz``)
            in radians.

        Returns
        -------
        ee.Image
            Volumetric kernel image with band name ``'kvol'``.
        """
        cos_sz = sun_zen.cos()
        cos_vz = view_zen.cos()
        cos_xi = (
            cos_vz.multiply(cos_sz)
            .add(view_zen.sin().multiply(sun_zen.sin()).multiply(rel_az.cos()))
            .clamp(-1.0, 1.0)
        )
        xi = cos_xi.acos()
        kvol = (
            ee.Image.constant(math.pi / 2.0).subtract(xi).multiply(cos_xi)
            .add(xi.sin())
            .divide(cos_sz.add(cos_vz).max(1e-6))
            .subtract(math.pi / 4.0)
            .rename('kvol')
        )
        return kvol

    def compute_kgeo(
        self,
        sun_zen: ee.Image,
        view_zen: ee.Image,
        rel_az: ee.Image,
    ) -> ee.Image:
        """
        Compute the Li-Sparse-Reciprocal geometric scattering kernel
        (Lucht et al., 2000, Eqs. 39–43) with ``h/b = 2`` and ``b/r = 1``.

        Parameters
        ----------
        sun_zen, view_zen, rel_az : ee.Image
            Solar zenith, unsigned view zenith (``>= 0``), and relative azimuth
            (``sunAz - viewAz``) in radians.

        Returns
        -------
        ee.Image
            Geometric kernel image with band name ``'kgeo'``.
        """
        # With b/r = 1.0 and zeniths clamped to [0, 1.55], theta' == theta
        sz = sun_zen.clamp(0.0, self._MAX_ZENITH_RAD)
        vz = view_zen.clamp(0.0, self._MAX_ZENITH_RAD)

        cos_sz = sz.cos().max(1e-6)
        cos_vz = vz.cos().max(1e-6)
        sec_sz = cos_sz.pow(-1.0)
        sec_vz = cos_vz.pow(-1.0)
        tan_sz = sz.tan()
        tan_vz = vz.tan()
        cos_phi = rel_az.cos()
        sin_phi = rel_az.sin()

        cos_xi = cos_vz.multiply(cos_sz).add(vz.sin().multiply(sz.sin()).multiply(cos_phi)).clamp(-1.0, 1.0)
        d_sq = (
            tan_sz.multiply(tan_sz)
            .add(tan_vz.multiply(tan_vz))
            .subtract(tan_sz.multiply(tan_vz).multiply(cos_phi).multiply(2.0))
            .max(0.0)
        )
        sec_sum = sec_sz.add(sec_vz)
        cross_term = tan_sz.multiply(tan_vz).multiply(sin_phi)
        cos_t = (
            d_sq.add(cross_term.multiply(cross_term)).sqrt()
            .multiply(self.LI_HB)
            .divide(sec_sum)
            .clamp(-1.0, 1.0)
        )
        t = cos_t.acos()
        overlap = t.subtract(t.sin().multiply(cos_t)).multiply(sec_sum).divide(math.pi)

        kgeo = (
            overlap
            .subtract(sec_sum)
            .add(cos_xi.add(1.0).multiply(0.5).multiply(sec_sz).multiply(sec_vz))
            .rename('kgeo')
        )
        return kgeo

    def compute_nadir_kernels_scalar(
        self,
        sun_zen_out: ee.Number,
    ) -> Tuple[ee.Number, ee.Number]:
        """
        Compute Ross-Thick (``kvol0``) and Li-Sparse-Reciprocal (``kgeo0``)
        at nadir view (``viewZen = 0, relAz = 0``) purely as per-scene scalars
        (``ee.Number``), avoiding redundant per-pixel trig when
        ``normalize_sun_zenith=True``.
        """
        sz = sun_zen_out.max(0.0).min(self._MAX_ZENITH_RAD)
        cos_sz = sz.cos().max(1e-6)
        sin_sz = sz.sin()
        tan_sz = sz.tan()
        sec_sz = ee.Number(1.0).divide(cos_sz)

        # At viewZen = 0: xi0 = sz, cos(vz) = 1, sin(vz) = 0, tan(vz) = 0, sec(vz) = 1
        kvol0 = (
            ee.Number(math.pi / 2.0).subtract(sz).multiply(cos_sz)
            .add(sin_sz)
            .divide(cos_sz.add(1.0))
            .subtract(math.pi / 4.0)
        )
        sec_sum0 = sec_sz.add(1.0)
        cos_t0 = tan_sz.multiply(self.LI_HB).divide(sec_sum0).max(-1.0).min(1.0)
        t0 = cos_t0.acos()
        overlap0 = t0.subtract(t0.sin().multiply(cos_t0)).multiply(sec_sum0).divide(math.pi)
        kgeo0 = overlap0.subtract(sec_sum0).add(cos_sz.add(1.0).multiply(0.5).multiply(sec_sz))
        return kvol0, kgeo0

    # ------------------------------------------------------------------
    # Step 4: Vectorised multi-band c-factor correction & single-image wrapper
    def correct_image(self, image: ee.Image,
        band_list: Optional[List[str]] = None,
        normalize_sun_zenith: bool = True,
        max_satellite_zenith: Optional[float] = None,
        verbose: bool = True,
    ) -> ee.Image:
        """
        Apply Roy et al. (2016b, 2017) RTLSR BRDF c-factor normalisation to a single image.

        Uses ``image.date()`` dynamically and extracts the actual tilted scene
        corners from ``image.geometry()``. Overwrites only ``band_list`` in-place
        so ancillary bands (e.g. ``THERMAL``, ``QA_PIXEL``) and all image properties
        (``system:time_start``, solar angles, ``system:index``) are preserved.

        Parameters
        ----------
        image : ee.Image
            Pre-processed image with standardised band names (output of
            ``rename_landsat_bands`` or ``rename_s2_bands``).
        band_list : list of str, optional
            Optical bands to correct. Defaults to ``DEFAULT_OPTICAL_BANDS``
            (``['BLUE','GREEN','RED','NIR','SWIR1','SWIR2']``). Pass
            ``BRDF_Correction.S2_OPTICAL_BANDS`` to also correct Sentinel-2 Red-Edge bands.
        normalize_sun_zenith : bool, optional
            If ``True`` (default), normalises both viewing angle (``viewZen=0``)
            and solar zenith to the NASA HLS (Claverie et al., 2018; HLS Product
            User Guide) latitude-dependent target angle ``sunZenOut`` (evaluated
            as per-scene scalars for lower EECU).
            If ``False``, performs view-angle-only normalisation using each pixel's
            observed ``sunZen``.
        max_satellite_zenith : float, optional
            Half-swath maximum view zenith angle in degrees. Defaults to ``7.5``
            for Landsat (``10.3`` automatically if any Sentinel-2 Red-Edge band
            is in ``band_list`` and ``max_satellite_zenith`` is omitted).
        verbose : bool, optional
            Log progress messages. Default: ``True``.

        Returns
        -------
        ee.Image
            BRDF-corrected image with original band structure and properties preserved.
        """
        if band_list is None:
            band_list = self.DEFAULT_OPTICAL_BANDS

        valid_bands = [b for b in band_list if b in self.BAND_COEFFICIENTS]
        if not valid_bands:
            raise ValueError(
                f"No supported BRDF bands in band_list={band_list}. "
                f"Supported: {list(self.BAND_COEFFICIENTS.keys())}"
            )

        if max_satellite_zenith is None:
            has_s2_red_edge = any(b.startswith('RED_EDGE') for b in valid_bands)
            max_satellite_zenith = self.S2_MAX_SATELLITE_ZENITH if has_s2_red_edge else self.MAX_SATELLITE_ZENITH

        try:
            if verbose:
                self.logger.info(
                    f"Applying RTLSR BRDF correction to bands={valid_bands} "
                    f"(normalize_sun_zenith={normalize_sun_zenith}, max_zenith={max_satellite_zenith} deg)"
                )

            date = image.date()
            geom = image.geometry()
            lon_lat = ee.Image.pixelLonLat()

            sun_az, sun_zen = self.compute_sun_angles(date, lon_lat=lon_lat)
            view_az, view_zen = self.compute_view_angles(
                geom,
                max_satellite_zenith=max_satellite_zenith,
                lon_lat=lon_lat,
            )
            rel_az = sun_az.subtract(view_az)

            # Observed geometry kernels (per-pixel)
            kvol = self.compute_kvol(sun_zen, view_zen, rel_az)
            kgeo = self.compute_kgeo(sun_zen, view_zen, rel_az)

            # Target nadir geometry kernels
            if normalize_sun_zenith:
                sun_zen_out = self.compute_sun_zen_out(geom)
                kvol0_num, kgeo0_num = self.compute_nadir_kernels_scalar(sun_zen_out)
                kvol0 = ee.Image.constant(kvol0_num)
                kgeo0 = ee.Image.constant(kgeo0_num)
            else:
                zero = ee.Image.constant(0.0)
                kvol0 = self.compute_kvol(sun_zen, zero, zero)
                kgeo0 = self.compute_kgeo(sun_zen, zero, zero)

            # Vectorised multi-band c-factor: pred = f_iso + f_vol*K_vol + f_geo*K_geo
            f_iso = ee.Image.constant([self.BAND_COEFFICIENTS[b]['f_iso'] for b in valid_bands]).rename(valid_bands)
            f_geo = ee.Image.constant([self.BAND_COEFFICIENTS[b]['f_geo'] for b in valid_bands]).rename(valid_bands)
            f_vol = ee.Image.constant([self.BAND_COEFFICIENTS[b]['f_vol'] for b in valid_bands]).rename(valid_bands)

            pred = f_iso.add(f_vol.multiply(kvol)).add(f_geo.multiply(kgeo))
            pred0 = f_iso.add(f_vol.multiply(kvol0)).add(f_geo.multiply(kgeo0))
            cfac = pred0.divide(pred)

            corrected_stack = image.select(valid_bands).multiply(cfac).toFloat().rename(valid_bands)

            return ee.Image(
                image
                .addBands(corrected_stack, valid_bands, True)
                .copyProperties(image, image.propertyNames())
            )
        except ee.EEException as e:
            self.logger.error(f"EEException in BRDF_Correction.correct_image: {e}")
            raise
        except Exception as e:
            self.logger.error(f"Unexpected error in BRDF_Correction.correct_image: {e}")
            raise

    # ------------------------------------------------------------------
    # Step 5: Collection-level wrapper
    # ------------------------------------------------------------------
    def correct_collection(
        self,
        collection: ee.ImageCollection,
        band_list: Optional[List[str]] = None,
        normalize_sun_zenith: bool = True,
        max_satellite_zenith: Optional[float] = None,
        verbose: bool = True,
    ) -> ee.ImageCollection:
        """
        Apply RTLSR BRDF c-factor correction lazily across an ``ee.ImageCollection``.

        Parameters
        ----------
        collection : ee.ImageCollection
            Filtered and pre-processed image collection.
        band_list : list of str, optional
            Optical bands to correct. Defaults to ``DEFAULT_OPTICAL_BANDS``.
        normalize_sun_zenith : bool, optional
            Normalise both view zenith and latitude-dependent solar zenith
            (default: ``True``).
        max_satellite_zenith : float, optional
            Half-swath maximum view zenith angle in degrees (auto-resolved from
            ``band_list`` when ``None``).
        verbose : bool, optional
            Log progress messages. Default: ``True``.

        Returns
        -------
        ee.ImageCollection
            Collection with every image BRDF-corrected.
        """
        if band_list is None:
            band_list = self.DEFAULT_OPTICAL_BANDS

        if verbose:
            self.logger.info(
                f"Mapping RTLSR BRDF correction over collection "
                f"(bands={band_list}, normalize_sun_zenith={normalize_sun_zenith})."
            )

        return collection.map(
            lambda img: self.correct_image(
                img,
                band_list=band_list,
                normalize_sun_zenith=normalize_sun_zenith,
                max_satellite_zenith=max_satellite_zenith,
                verbose=False,
            )
        )
#Pseudo-Invariant Feature (PIF) relative radiometric normalization
class PIF_Normalization:
    """
    Pseudo-Invariant Feature (PIF) relative radiometric normalization
    between a historical/source composite and a baseline/reference composite.
    Supports methods to automatically determine Pseudo Invariant Features (PIFs) and compute a per-band linear transform.

    1. **Spectral Distance (``ee.Image.spectralDistance``):** Computes per-pixel
       spectral dissimilarity (``'sid'`` Spectral Information Divergence, ``'sam'``
       Spectral Angle Mapper, or ``'sed'`` Squared Euclidean Distance) across common
       optical bands. For ``'sid'``, bands are clamped to ``>= 1e-4`` so slight
       negative Landsat C2 SR pixels over water/shadows do not produce ``NaN``.
    2. **Automatic PIF Mask (``ee.Reducer.percentile``):** Selects the most
       spectrally invariant ``pif_percentile``% of pixels (default ``10%``) as
       pseudo-invariant features — zero manual polygons required.
    3. **Server-Side Linear Fit (``ee.Reducer.linearFit``):** Fits a per-band linear
       transform (``y = scale * x + offset``) strictly on PIF pixels and applies it
       to the full ``source_image``. Any band with a null or out-of-bounds slope
       (outside ``scale_bounds``, default ``(0.5, 2.0)``) safely falls back to
       identity (``scale=1.0, offset=0.0``) purely server-side.

    Reference
    ---------
    https://developers.google.com/earth-engine/tutorials/community/pseudo-invariant-feature-matching
    """

    DEFAULT_OPTICAL_BANDS: List[str] = ['BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2']
    SUPPORTED_METRICS = ('sid', 'sam', 'sed')
    PIF_VALIDATION_ADVISORY: str = (
        "Recommendation (Sujaswara et al., 2026): PIF-backdated historical validation "
        "is most reliable for spectrally distinct, structurally stable classes (e.g., "
        "mature forest, water, mangrove, established urban). Fast-cycling commodity "
        "plantations (oil palm, acacia, eucalyptus) and rotational croplands may "
        "undergo canopy change without crossing the spectral distance threshold; "
        "treat PIF validation as an advisory check and optionally pass "
        "stable_classes or exclude_classes to restrict evaluation."
    )

    def __init__(self, log_level: int = logging.INFO) -> None:
        ensure_ee_initialized()
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.setLevel(log_level)
        self.logger.info("PIF_Normalization initialized.")

    @classmethod
    def _validate_params(
        cls,
        metric: str,
        pif_percentile: float,
        scale_bounds: Tuple[float, float],
    ) -> str:
        metric_key = str(metric).strip().lower()
        if metric_key not in cls.SUPPORTED_METRICS:
            raise ValueError(
                f"Unsupported PIF spectralDistance metric '{metric}'. "
                f"Supported: {list(cls.SUPPORTED_METRICS)}"
            )
        if not (0.0 < float(pif_percentile) < 100.0):
            raise ValueError(
                f"pif_percentile must be strictly between 0 and 100, got {pif_percentile}."
            )
        lo, hi = float(scale_bounds[0]), float(scale_bounds[1])
        if lo <= 0.0 or hi <= lo:
            raise ValueError(
                f"scale_bounds must satisfy 0 < min_scale < max_scale, got {scale_bounds}."
            )
        return metric_key
    #compute the spectral distance image and binary PIF mask isolating the most spectrally invariant pixels
    #PIF usually manually define, but this function automatically detects possible PIF candidates
    def compute_pif_mask(self, source_image: ee.Image,
        reference_image: ee.Image,
        region: Any,
        bands: Optional[Sequence[str]] = None,
        metric: str = 'sid',
        pif_percentile: float = 10.0,
        scale: int = 30,
        max_pixels: float = 1e9,
        tile_scale: int = 4,
    ) -> Tuple[ee.Image, ee.Image]:
        """
        Compute the spectral distance image and binary PIF mask isolating the most
        spectrally invariant ``pif_percentile``% of pixels within ``region``.

        Returns
        -------
        tuple of (ee.Image, ee.Image)
            ``(pif_mask, distance_image)``.
        """
        metric_key = self._validate_params(metric, pif_percentile, (0.5, 2.0))
        band_list = list(bands) if bands is not None else list(self.DEFAULT_OPTICAL_BANDS)
        if not band_list:
            raise ValueError("bands must contain at least one band name.")

        geometry = region.geometry() if isinstance(region, ee.FeatureCollection) else region

        src_sel = source_image.select(band_list).toFloat()
        ref_sel = reference_image.select(band_list).toFloat()

        # Require valid (unmasked) pixels in both images across all selected bands
        joint_mask = src_sel.mask().reduce(ee.Reducer.min()).And(
            ref_sel.mask().reduce(ee.Reducer.min())
        )
        src_clean = src_sel.updateMask(joint_mask)
        ref_clean = ref_sel.updateMask(joint_mask)

        # SID takes log(p/q), so clamp <= 0 reflectance (e.g. dark water in Landsat C2 SR)
        if metric_key == 'sid':
            src_for_dist = src_clean.max(1e-4)
            ref_for_dist = ref_clean.max(1e-4)
        else:
            src_for_dist = src_clean
            ref_for_dist = ref_clean

        distance_img = (
            src_for_dist.spectralDistance(ref_for_dist, metric_key)
            .rename('distance')
            .updateMask(joint_mask)
        )

        pct_dict = distance_img.reduceRegion(
            reducer=ee.Reducer.percentile([float(pif_percentile)]),
            geometry=geometry,
            scale=scale,
            maxPixels=max_pixels,
            bestEffort=True,
            tileScale=tile_scale,
        )
        threshold = ee.Number(
            ee.List([pct_dict.get('distance'), 0.0]).reduce(ee.Reducer.firstNonNull())
        )
        pif_mask = distance_img.lte(threshold).selfMask().rename('pif_mask')
        return pif_mask, distance_img
    
    #function to normalize the source image to the reference image using the PIF mask and linear regression
    def normalize_image(self, source_image: ee.Image, reference_image: ee.Image,
        region: Any,
        bands: Optional[Sequence[str]] = None,
        metric: str = 'sid',
        pif_percentile: float = 10.0,
        scale: int = 30,
        max_pixels: float = 1e9,
        tile_scale: int = 4,
        scale_bounds: Tuple[float, float] = (0.5, 2.0),
        return_diagnostics: bool = False,
        verbose: bool = True,
    ) -> Union[ee.Image, Dict[str, Any]]:
        """
        Radiometrically normalize ``source_image`` onto ``reference_image`` via
        server-side per-band linear regression over automatically detected PIF pixels.

        Parameters
        ----------
        source_image : ee.Image
            Hsistorical / target composite to normalize.
        reference_image : ee.Image
            Baseline / reference composite.
        region : ee.Geometry or ee.FeatureCollection
            Area of interest used to locate PIFs and fit linear coefficients.
        bands : sequence of str, optional
            Optical bands to normalize (defaults to ``DEFAULT_OPTICAL_BANDS``).
            Any other bands on ``source_image`` (e.g. ``THERMAL``) pass through unchanged.
        metric : {'sid', 'sam', 'sed'}, default='sid'
            Spectral distance metric passed to ``ee.Image.spectralDistance``.
        pif_percentile : float, default=10.0
            Lower percentile (0-100) of spectral distance kept as PIF pixels.
        scale_bounds : tuple of (float, float), default=(0.5, 2.0)
            Valid physical range for fitted linear slope. Bands whose fit falls
            outside this range (or is null) fall back to identity ``(1.0, 0.0)``.
        return_diagnostics : bool, default=False
            If True, returns ``{'image', 'pif_mask', 'distance_image', 'coefficients'}``
            instead of only the normalized ``ee.Image``.
        """
        metric_key = self._validate_params(metric, pif_percentile, scale_bounds)
        band_list = list(bands) if bands is not None else list(self.DEFAULT_OPTICAL_BANDS)
        geometry = region.geometry() if isinstance(region, ee.FeatureCollection) else region

        if verbose:
            self.logger.info(
                f"Applying PIF normalization (metric={metric_key}, "
                f"pif_percentile={pif_percentile}%, bands={band_list}, scale={scale}m)"
            )

        pif_mask, distance_img = self.compute_pif_mask(
            source_image=source_image,
            reference_image=reference_image,
            region=geometry,
            bands=band_list,
            metric=metric_key,
            pif_percentile=pif_percentile,
            scale=scale,
            max_pixels=max_pixels,
            tile_scale=tile_scale,
        )

        min_slope, max_slope = float(scale_bounds[0]), float(scale_bounds[1])
        normalized_bands: List[ee.Image] = []
        coeffs_server: Dict[str, ee.Dictionary] = {}

        for b in band_list:
            pair_img = (
                ee.Image.cat([
                    source_image.select(b).toFloat().rename('x'),
                    reference_image.select(b).toFloat().rename('y'),
                ])
                .updateMask(pif_mask)
            )
            fit = pair_img.reduceRegion(
                reducer=ee.Reducer.linearFit(),
                geometry=geometry,
                scale=scale,
                maxPixels=max_pixels, # type: ignore
                bestEffort=True,
                tileScale=tile_scale,
            )
            raw_scale = ee.Number(
                ee.List([fit.get('scale'), 1.0]).reduce(ee.Reducer.firstNonNull())
            )
            raw_offset = ee.Number(
                ee.List([fit.get('offset'), 0.0]).reduce(ee.Reducer.firstNonNull())
            )
            valid_slope = raw_scale.gte(min_slope).And(raw_scale.lte(max_slope))
            safe_scale = ee.Number(ee.Algorithms.If(valid_slope, raw_scale, 1.0))
            safe_offset = ee.Number(ee.Algorithms.If(valid_slope, raw_offset, 0.0))

            coeffs_server[b] = ee.Dictionary({
                'scale': safe_scale,
                'offset': safe_offset,
                'raw_scale': raw_scale,
                'raw_offset': raw_offset,
                'used_fallback': valid_slope.Not(),
            })
            norm_b = (
                source_image.select(b)
                .toFloat()
                .multiply(safe_scale)
                .add(safe_offset)
                .rename(b)
            )
            normalized_bands.append(norm_b)

        norm_stack = ee.Image.cat(normalized_bands)
        result_img = ee.Image(
            source_image
            .addBands(norm_stack.select(band_list), band_list, True)
            .copyProperties(source_image, source_image.propertyNames())
        )

        if return_diagnostics:
            return {
                'image': result_img,
                'pif_mask': pif_mask,
                'distance_image': distance_img,
                'coefficients': ee.Dictionary(coeffs_server),
            }
        return result_img
    #use implemented PIF normalization to backdate historical validation points
    #should only be use as an advisory check for stable classes, not for fast-cycling plantations or rotational croplands
    @staticmethod
    def _to_validation_fc(reference_validation: Any, class_property: str) -> ee.FeatureCollection:
        """Normalize point validation inputs (FeatureCollection, GeoDataFrame, or path) to an ee.FeatureCollection."""
        if reference_validation is None:
            raise ValueError("reference_validation must not be None.")
        if isinstance(reference_validation, ee.FeatureCollection):
            return reference_validation

        import pandas as pd
        if isinstance(reference_validation, pd.DataFrame):
            if reference_validation.empty:
                raise ValueError("reference_validation GeoDataFrame is empty.")
            from .input_utils import EE_converter
            cols = [c for c in (class_property, 'geometry') if c in reference_validation.columns]
            sub_gdf = (
                reference_validation[cols]
                if 'geometry' in cols and class_property in cols
                else reference_validation
            )
            return EE_converter(verbose=False).convert_roi_gdf(sub_gdf)

        if isinstance(reference_validation, str):
            low = reference_validation.lower()
            if low.endswith(('.shp', '.geojson', '.gpkg', '.kml')):
                import geopandas as gpd
                from .input_utils import EE_converter
                gdf = gpd.read_file(reference_validation)
                if gdf.empty:
                    raise ValueError(f"Validation file '{reference_validation}' contains no features.")
                cols = [c for c in (class_property, 'geometry') if c in gdf.columns]
                sub_gdf = gdf[cols] if 'geometry' in cols and class_property in cols else gdf
                return EE_converter(verbose=False).convert_roi_gdf(sub_gdf)
            return ee.FeatureCollection(reference_validation)

        return reference_validation

    @staticmethod
    def _build_retention_summary(
        original_hist: Dict[str, Any],
        candidate_hist: Dict[str, Any],
        retained_hist: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Compute per-class and overall PIF validation retention counts and rates."""
        def _parse_hist(raw: Optional[Dict[str, Any]]) -> Dict[int, int]:
            parsed: Dict[int, int] = {}
            for k, v in (raw or {}).items():
                try:
                    cid = int(float(str(k)))
                except (TypeError, ValueError):
                    continue
                parsed[cid] = int(round(float(v or 0)))
            return parsed

        orig = _parse_hist(original_hist)
        cand = _parse_hist(candidate_hist)
        ret = _parse_hist(retained_hist)

        all_ids = sorted(set(orig.keys()) | set(cand.keys()) | set(ret.keys()))
        per_class: Dict[int, Dict[str, Any]] = {}
        for cid in all_ids:
            o_cnt = orig.get(cid, 0)
            c_cnt = cand.get(cid, 0)
            r_cnt = ret.get(cid, 0)
            rate = (r_cnt / float(c_cnt)) if c_cnt > 0 else 0.0
            per_class[cid] = {
                'original': o_cnt,
                'candidate': c_cnt,
                'retained': r_cnt,
                'retention_rate': round(rate, 4),
            }

        total_orig = sum(orig.values())
        total_cand = sum(cand.values())
        total_ret = sum(ret.values())
        overall_rate = (total_ret / float(total_cand)) if total_cand > 0 else 0.0

        return {
            'per_class': per_class,
            'total_original': total_orig,
            'total_candidate': total_cand,
            'total_retained': total_ret,
            'overall_retention_rate': round(overall_rate, 4),
        }

    def backdate_validation_samples(
        self,
        reference_validation: Any,
        reference_image: ee.Image,
        target_image: ee.Image,
        region: Any,
        class_property: str = 'class_id',
        bands: Optional[Sequence[str]] = None,
        metric: str = 'sid',
        pif_percentile: float = 10.0,
        scale: int = 30,
        max_pixels: float = 1e9,
        tile_scale: int = 4,
        exclude_classes: Optional[Sequence[int]] = None,
        stable_classes: Optional[Sequence[int]] = None,
        compute_summary: bool = True,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Backdate point-based ``reference_validation`` samples to a historical
        ``target_image`` by retaining only points inside the Pseudo-Invariant
        Feature (PIF) mask (Sujaswara et al., 2026).

        This is an **advisory** historical validation helper: PIF matching is
        most reliable for structurally stable classes (mature forest, water,
        mangrove, established urban) and less reliable for fast-cycling
        plantations and rotational croplands. No classes are excluded by default
        unless ``stable_classes`` or ``exclude_classes`` is supplied.

        Parameters
        ----------
        reference_validation : ee.FeatureCollection, GeoDataFrame, or str
            Modern/reference validation points containing ``class_property``.
        reference_image : ee.Image
            Baseline/reference optical composite.
        target_image : ee.Image
            Historical/target optical composite.
        region : ee.Geometry or ee.FeatureCollection
            Area of interest used to compute the PIF spectral distance threshold.
        class_property : str, default='class_id'
            Property name holding integer ground-truth class IDs.
        bands : sequence of str, optional
            Common optical bands for spectral distance (defaults to
            ``DEFAULT_OPTICAL_BANDS``).
        metric : {'sid', 'sam', 'sed'}, default='sid'
            Spectral distance metric for ``compute_pif_mask``.
        pif_percentile : float, default=10.0
            Lower percentile (0–100) of spectral distance kept as PIF pixels.
        exclude_classes : sequence of int, optional
            Optional class IDs to exclude before PIF backdating (e.g., fast-cycling
            plantations/croplands). Mutually exclusive with ``stable_classes``.
        stable_classes : sequence of int, optional
            Optional allowlist of structurally stable class IDs to retain.
            Mutually exclusive with ``exclude_classes``.
        compute_summary : bool, default=True
            If True, fetches original vs. PIF-retained per-class counts in a
            single ``ee.Dictionary(...).getInfo()`` RPC.

        Returns
        -------
        dict
            ``{'validation_data', 'pif_mask', 'distance_image', 'retention_summary',
            'advisory', 'metric', 'pif_percentile', 'stable_classes', 'exclude_classes'}``.
        """
        metric_key = self._validate_params(metric, pif_percentile, (0.5, 2.0))
        if stable_classes is not None and exclude_classes is not None:
            raise ValueError(
                "Pass either stable_classes or exclude_classes, not both."
            )

        source_fc = self._to_validation_fc(reference_validation, class_property=class_property)

        stable_list = [int(c) for c in stable_classes] if stable_classes is not None else None
        exclude_list = [int(c) for c in exclude_classes] if exclude_classes is not None else None

        if stable_list is not None:
            candidate_fc = source_fc.filter(ee.Filter.inList(class_property, stable_list))
        elif exclude_list is not None:
            candidate_fc = source_fc.filter(ee.Filter.inList(class_property, exclude_list).Not())
        else:
            candidate_fc = source_fc

        pif_mask, distance_img = self.compute_pif_mask(
            source_image=target_image,
            reference_image=reference_image,
            region=region,
            bands=bands,
            metric=metric_key,
            pif_percentile=pif_percentile,
            scale=scale,
            max_pixels=max_pixels,
            tile_scale=tile_scale,
        )

        pif_eval_img = (
            pif_mask.unmask(0)
            .toInt()
            .rename('_is_pif')
            .addBands(distance_img.rename('_pif_dist'))
        )
        sampled_fc = pif_eval_img.sampleRegions(
            collection=candidate_fc,
            properties=[class_property],
            scale=scale,
            tileScale=tile_scale,
            geometries=True,
        )
        backdated_fc = sampled_fc.filter(ee.Filter.eq('_is_pif', 1))

        retention_summary: Optional[Dict[str, Any]] = None
        if compute_summary:
            raw_summary = ee.Dictionary({
                'original_hist': source_fc.aggregate_histogram(class_property),
                'candidate_hist': candidate_fc.aggregate_histogram(class_property),
                'retained_hist': backdated_fc.aggregate_histogram(class_property),
            }).getInfo() or {}
            retention_summary = self._build_retention_summary(
                original_hist=raw_summary.get('original_hist') or {},
                candidate_hist=raw_summary.get('candidate_hist') or {},
                retained_hist=raw_summary.get('retained_hist') or {},
            )
            if verbose:
                self.logger.info(
                    "PIF validation backdating (metric=%s, p=%.1f%%): retained %d / %d candidate points (%.1f%%).",
                    metric_key,
                    float(pif_percentile),
                    retention_summary['total_retained'],
                    retention_summary['total_candidate'],
                    retention_summary['overall_retention_rate'] * 100.0,
                )
                if retention_summary['total_retained'] == 0:
                    self.logger.warning(
                        "PIF validation backdating retained 0 points at pif_percentile=%.1f%%.",
                        float(pif_percentile),
                    )
                self.logger.info(self.PIF_VALIDATION_ADVISORY)

        return {
            'validation_data': backdated_fc,
            'pif_mask': pif_mask,
            'distance_image': distance_img,
            'retention_summary': retention_summary,
            'advisory': self.PIF_VALIDATION_ADVISORY,
            'metric': metric_key,
            'pif_percentile': float(pif_percentile),
            'stable_classes': stable_list,
            'exclude_classes': exclude_list,
        }
