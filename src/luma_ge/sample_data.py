"""
Module 3 Backend - Training Data Management

This module provides training data loading and processing functionality.
"""
import pandas as pd
import geopandas as gpd
import ee
from typing import Dict, List, Optional, Any, Tuple, Union
import logging
from shapely.geometry import shape
from .ee_config import ensure_ee_initialized

# Configure logging
logger = logging.getLogger(__name__)


def _union_gdf_geometry(gdf: gpd.GeoDataFrame):
    """Reproject a GeoDataFrame to EPSG:4326 (if CRS is set) and union all geometries."""
    if gdf is None or gdf.empty:
        return None
    if gdf.crs is not None and str(gdf.crs).upper() != 'EPSG:4326':
        gdf = gdf.to_crs('EPSG:4326')
    if hasattr(gdf.geometry, 'union_all'):
        return gdf.geometry.union_all()
    return gdf.geometry.unary_union


def _is_ee_object(obj: Any) -> bool:
    ee_types = tuple(t for t in (ee.Geometry, ee.FeatureCollection) if isinstance(t, type))
    return bool(ee_types) and isinstance(obj, ee_types)


def _aoi_to_ee_geometry(aoi_geometry: Any):
    """Convert a GeoDataFrame, Shapely geometry, or EE geometry into an EE geometry in EPSG:4326."""
    if aoi_geometry is None:
        return None
    if _is_ee_object(aoi_geometry):
        return aoi_geometry
    if hasattr(aoi_geometry, 'geometry') and hasattr(aoi_geometry.geometry, 'iloc'):
        union_geom = _union_gdf_geometry(aoi_geometry)
        if union_geom is None or union_geom.is_empty:
            return None
        return ee.Geometry(union_geom.__geo_interface__)
    if hasattr(aoi_geometry, '__geo_interface__'):
        return ee.Geometry(aoi_geometry.__geo_interface__)
    return aoi_geometry


def _filter_gdf_by_aoi(training_gdf: gpd.GeoDataFrame, aoi_geometry: Any) -> gpd.GeoDataFrame:
    """Spatially filter an EPSG:4326 GeoDataFrame against a GeoDataFrame or Shapely AOI."""
    if aoi_geometry is None or training_gdf is None or training_gdf.empty:
        return training_gdf
    if _is_ee_object(aoi_geometry):
        return training_gdf
    if hasattr(aoi_geometry, 'geometry') and hasattr(aoi_geometry.geometry, 'iloc'):
        aoi_geom = _union_gdf_geometry(aoi_geometry)
    elif hasattr(aoi_geometry, 'geom_type'):
        aoi_geom = aoi_geometry
    elif hasattr(aoi_geometry, '__geo_interface__'):
        aoi_geom = shape(aoi_geometry.__geo_interface__)
    else:
        return training_gdf
    if aoi_geom is None or aoi_geom.is_empty:
        return training_gdf.iloc[0:0].copy()
    mask = training_gdf.geometry.intersects(aoi_geom)
    return training_gdf.loc[mask].copy()


_IGNORED_AUTO_FIELDS = frozenset({
    'geometry', 'index', 'fid', 'objectid', 'oid', 'gid', 'orig_fid',
    'shape_area', 'shape_leng', 'shape_length', 'system:index', 'system:time_start',
})
_CLASS_FIELD_HINTS = ('id_kelas', 'class_id', 'kelas', 'class', 'lulc', 'tupla', 'code', 'id')
_SCHEME_NAME_COLUMNS = ('Land Cover Class', 'Class Name', 'LULC_Type', 'class_name', 'class')


def _extract_scheme_id_name_map(
    landcover_df: Optional[pd.DataFrame],
) -> Tuple[List[int], Dict[int, str], set]:
    """Extract valid integer IDs, ``{id: name}`` mapping, and lowercased valid names from ``landcover_df``."""
    valid_ids: List[int] = []
    id_to_name: Dict[int, str] = {}
    valid_names_lower: set = set()
    if landcover_df is None or not isinstance(landcover_df, pd.DataFrame) or landcover_df.empty:
        return valid_ids, id_to_name, valid_names_lower

    name_col = next((c for c in _SCHEME_NAME_COLUMNS if c in landcover_df.columns), None)
    if 'ID' in landcover_df.columns:
        for _, row in landcover_df.iterrows():
            raw_id = row['ID']
            if pd.isna(raw_id):
                continue
            try:
                cid = int(raw_id)
            except (TypeError, ValueError):
                continue
            valid_ids.append(cid)
            if name_col is not None and not pd.isna(row[name_col]):
                cname = str(row[name_col]).strip()
                id_to_name[cid] = cname
                valid_names_lower.add(cname.lower())
    elif name_col is not None:
        for val in landcover_df[name_col].dropna().tolist():
            valid_names_lower.add(str(val).strip().lower())

    return valid_ids, id_to_name, valid_names_lower


def _field_hint_priority(col_name: str) -> int:
    """Higher score for column names that resemble land-cover class fields."""
    low = str(col_name).strip().lower()
    for idx, token in enumerate(_CLASS_FIELD_HINTS):
        if low == token:
            return 100 - idx
    for idx, token in enumerate(_CLASS_FIELD_HINTS):
        if token in low:
            return 50 - idx
    return 0


def _score_candidate_values(
    values: List[Any],
    valid_id_set: set,
    valid_names_lower: set,
    use_class_ids: bool,
) -> float:
    """Return fraction of distinct non-null values matching the scheme, or -1.0 if incompatible."""
    non_null = [v for v in values if v is not None and not (isinstance(v, float) and pd.isna(v))]
    if not non_null:
        return -1.0

    if use_class_ids:
        if not valid_id_set:
            return -1.0
        matched = 0
        for v in non_null:
            if isinstance(v, bool):
                return -1.0
            try:
                fv = float(v)
                if not fv.is_integer():
                    return -1.0
                iv = int(fv)
            except (TypeError, ValueError):
                return -1.0
            if iv in valid_id_set:
                matched += 1
        return matched / len(non_null)

    if not valid_names_lower:
        return -1.0
    matched = sum(1 for v in non_null if str(v).strip().lower() in valid_names_lower)
    return matched / len(non_null)


def detect_matching_class_field(
    obj: Any,
    landcover_df: Optional[pd.DataFrame],
    use_class_ids: bool = True,
    available_props: Optional[List[str]] = None,
    min_match_rate: float = 0.8,
) -> Optional[str]:
    """
    Auto-detect which column/property on a ``GeoDataFrame`` or ``ee.FeatureCollection``
    matches ``landcover_df`` class IDs (or class names), ignoring system/FID columns.
    """
    valid_ids, _, valid_names_lower = _extract_scheme_id_name_map(landcover_df)
    valid_id_set = set(valid_ids)
    if use_class_ids and not valid_id_set:
        return None
    if not use_class_ids and not valid_names_lower:
        return None

    if isinstance(obj, gpd.GeoDataFrame):
        candidates = [
            c for c in obj.columns
            if str(c).strip().lower() not in _IGNORED_AUTO_FIELDS
            and not str(c).startswith('system:')
        ]
        # Sort by class-name hint priority so exact/class-like columns win ties
        candidates.sort(key=_field_hint_priority, reverse=True)
        best_col = None
        best_score = -1.0
        for col in candidates:
            vals = obj[col].dropna().unique().tolist()
            score = _score_candidate_values(vals, valid_id_set, valid_names_lower, use_class_ids)
            if score >= min_match_rate and score > best_score:
                best_score = score
                best_col = col
                if best_score == 1.0 and _field_hint_priority(col) > 0:
                    break
        return best_col

    if isinstance(obj, ee.FeatureCollection):
        props = list(available_props) if available_props is not None else list(obj.first().propertyNames().getInfo() or [])
        candidates = [
            p for p in props
            if str(p).strip().lower() not in _IGNORED_AUTO_FIELDS
            and not str(p).startswith('system:')
        ]
        candidates.sort(key=_field_hint_priority, reverse=True)
        best_col = None
        best_score = -1.0
        for prop in candidates:
            try:
                vals = obj.aggregate_array(prop).distinct().getInfo() or []
            except Exception:
                continue
            score = _score_candidate_values(vals, valid_id_set, valid_names_lower, use_class_ids)
            if score >= min_match_rate and score > best_score:
                best_score = score
                best_col = prop
                if best_score == 1.0 and _field_hint_priority(prop) > 0:
                    break
        return best_col

    return None


def normalize_class_properties(
    obj: Any,
    src_field: str,
    canonical_field: str,
    use_class_ids: bool = True,
    src_name_field: Optional[str] = None,
    canonical_name_field: Optional[str] = None,
    landcover_df: Optional[pd.DataFrame] = None,
    available_props: Optional[List[str]] = None,
) -> Any:
    """
    Normalize a period's ``GeoDataFrame`` or ``ee.FeatureCollection`` so its class ID
    property matches ``canonical_field`` (and optionally populates ``canonical_name_field``
    from ``src_name_field`` or ``landcover_df``).
    """
    _, id_to_name, _ = _extract_scheme_id_name_map(landcover_df)

    if isinstance(obj, gpd.GeoDataFrame):
        out = obj.copy()
        if src_field != canonical_field and src_field in out.columns:
            col_vals = out[src_field]
            if use_class_ids:
                num_vals = pd.to_numeric(col_vals, errors='coerce')
                if not num_vals.isna().all():
                    col_vals = num_vals.astype('Int64')
            out[canonical_field] = col_vals

        if canonical_name_field and canonical_name_field not in out.columns:
            if src_name_field and src_name_field in out.columns:
                out[canonical_name_field] = out[src_name_field]
            elif use_class_ids and id_to_name and canonical_field in out.columns:
                out[canonical_name_field] = out[canonical_field].map(
                    lambda v: id_to_name.get(int(v), '') if pd.notna(v) else ''
                )
        return out

    if isinstance(obj, ee.FeatureCollection):
        props_set = set(available_props) if available_props is not None else set()
        need_id_rename = src_field != canonical_field
        need_name_copy = bool(
            canonical_name_field
            and canonical_name_field not in props_set
            and src_name_field
            and src_name_field in props_set
        )
        need_name_enrich = bool(
            canonical_name_field
            and canonical_name_field not in props_set
            and not need_name_copy
            and use_class_ids
            and id_to_name
        )

        if not (need_id_rename or need_name_copy or need_name_enrich):
            return obj

        name_dict_ee = (
            ee.Dictionary({str(k): str(v) for k, v in id_to_name.items()})
            if need_name_enrich
            else None
        )

        def _normalize_feature(ft):
            updates = {}
            if need_id_rename:
                raw_val = ft.get(src_field)
                updates[canonical_field] = ee.Number(raw_val).int() if use_class_ids else raw_val
            if need_name_copy:
                updates[canonical_name_field] = ft.get(src_name_field)
            elif need_name_enrich and name_dict_ee is not None:
                id_val = ft.get(src_field) if need_id_rename else ft.get(canonical_field)
                updates[canonical_name_field] = name_dict_ee.get(ee.Number(id_val).int().format(), '')
            return ft.set(updates)

        return obj.map(_normalize_feature)

    return obj


class SyncTrainData:
    """Training data synchronization functionality."""
    
    @staticmethod
    def LoadTrainData(
        landcover_df,
        aoi_geometry,
        training_shp_path=None,
        training_ee_path=None,
        raise_on_error: bool = False,
    ):
        """Load training data from EE asset or shapefile."""
        try:
            if training_ee_path:
                ensure_ee_initialized()
                logger.info(f"Loading training data from EE asset: {training_ee_path}")
                
                # Test Earth Engine authentication and asset access
                try:
                    # Load from Earth Engine asset
                    training_fc = ee.FeatureCollection(training_ee_path)
                    
                    # Get initial count
                    initial_count = training_fc.size().getInfo()
                    logger.info(f"Initial feature count: {initial_count}")
                    
                    if initial_count == 0:
                        raise Exception(f"Earth Engine asset '{training_ee_path}' contains 0 features")
                        
                except Exception as ee_error:
                    logger.error(f"Failed to access Earth Engine asset: {ee_error}")
                    raise Exception(f"Cannot access Earth Engine asset '{training_ee_path}': {str(ee_error)}")
                
                collection_size = initial_count
                # Filter by AOI if provided
                if aoi_geometry is not None:
                    logger.info("Filtering by AOI bounds...")
                    logger.info(f"AOI geometry type: {type(aoi_geometry)}")
                    ee_geom = _aoi_to_ee_geometry(aoi_geometry)
                    if ee_geom is not None:
                        training_fc = training_fc.filterBounds(ee_geom)
                        collection_size = training_fc.size().getInfo()
                        logger.info(f"Features after AOI filter: {collection_size}")
                        
                        if collection_size == 0:
                            logger.warning("AOI filtering resulted in 0 features inside the provided AOI")
                            return {
                                'training_data': gpd.GeoDataFrame(columns=['kelas', 'geometry'], crs='EPSG:4326'),
                                'landcover_df': landcover_df,
                                'class_field': 'kelas',
                                'aoi_geometry': aoi_geometry,
                                'validation_results': {
                                    'total_points': 0,
                                    'valid_points': 0,
                                    'points_after_class_filter': 0,
                                    'invalid_classes': [],
                                    'outside_aoi': [],
                                    'insufficient_samples': [],
                                    'warnings': ['No training data found in AOI']
                                }
                            }
                
                # Manual conversion to GeoDataFrame with size limit
                logger.info("Converting to GeoDataFrame...")
                logger.info(f"Collection size: {collection_size}")
                
                # If collection is larger than 5000, use stratified sampling to ensure class representation
                if collection_size > 6000: # type: ignore
                    logger.info(f"Collection has {collection_size} features, implementing stratified sampling for class representation")
                    
                    try:
                        # Get unique classes and their counts
                        class_field = 'kelas'  # The field containing class information
                        unique_classes_info = training_fc.aggregate_array(class_field).distinct().getInfo()
                        unique_classes: List[Any] = (
                            list(unique_classes_info)
                            if isinstance(unique_classes_info, (list, tuple))
                            else []
                        )
                        if not unique_classes:
                            raise ValueError("No class values found in training data")

                        logger.info(f"Found {len(unique_classes)} unique classes: {unique_classes}")
                        
                        # Calculate samples per class (aim for 5000 total)
                        target_total = 5000
                        base_samples_per_class = target_total // len(unique_classes)
                        remaining_samples = target_total % len(unique_classes)
                        
                        logger.info(f"Target: {target_total} samples, Base per class: {base_samples_per_class}")
                        
                        all_features = []
                        class_counts = {}
                        
                        for i, class_value in enumerate(unique_classes):
                            try:
                                # Calculate samples for this class
                                samples_for_class = base_samples_per_class
                                if i < remaining_samples:  # Distribute remaining samples to first few classes
                                    samples_for_class += 1
                                
                                logger.info(f"Sampling class {class_value}: targeting {samples_for_class} samples")
                                
                                # Filter by class and get count
                                class_fc = training_fc.filter(ee.Filter.eq(class_field, class_value))
                                class_size = class_fc.size().getInfo()
                                
                                if class_size == 0:
                                    logger.warning(f"Class {class_value} has no features, skipping")
                                    continue
                                
                                # Sample from this class
                                actual_samples = min(samples_for_class, class_size)
                                if class_size <= samples_for_class:
                                    # Take all features if class has fewer than target
                                    sampled_fc = class_fc
                                    logger.info(f"Class {class_value}: taking all {class_size} features")
                                else:
                                    # Random sample if class has more than target
                                    sampled_fc = class_fc.randomColumn('random', 42).sort('random').limit(actual_samples)
                                    logger.info(f"Class {class_value}: sampling {actual_samples} from {class_size} features")
                                
                                # Get the features
                                class_info = sampled_fc.getInfo()
                                class_features = class_info['features']
                                
                                all_features.extend(class_features)
                                class_counts[class_value] = len(class_features)
                                
                                logger.info(f"Class {class_value}: collected {len(class_features)} features")
                                
                            except Exception as class_error:
                                logger.error(f"Error sampling class {class_value}: {class_error}")
                                continue
                        
                        # Create combined feature info
                        info = {
                            'type': 'FeatureCollection',
                            'features': all_features
                        }
                        features = all_features
                        
                        # Log final class distribution
                        logger.info(f"Stratified sampling complete: {len(features)} total features")
                        for class_val, count in class_counts.items():
                            percentage = (count / len(features)) * 100 if len(features) > 0 else 0
                            logger.info(f"  Class {class_val}: {count} features ({percentage:.1f}%)")
                        
                    except Exception as stratified_error:
                        logger.error(f"Stratified sampling failed: {stratified_error}")
                        logger.info("Falling back to simple random sampling")
                        # Fallback to simple random sampling
                        training_fc = training_fc.randomColumn('random', 42).sort('random').limit(5000)
                        info = training_fc.getInfo()
                        features = info['features']
                    
                else:
                    # For collections <= 5000, load normally
                    logger.info(f"Collection size ({collection_size}) is within normal limits, loading directly")
                    info = training_fc.getInfo()
                    features = info['features'] # type: ignore
                
                if collection_size == 0:
                    logger.warning("No features found in collection")
                    return {
                        'training_data': gpd.GeoDataFrame(columns=['kelas', 'geometry']),
                        'landcover_df': landcover_df,
                        'class_field': 'kelas',
                        'validation_results': {
                            'total_points': 0,
                            'valid_points': 0,
                            'points_after_class_filter': 0,
                            'invalid_classes': [],
                            'outside_aoi': [],
                            'insufficient_samples': [],
                            'warnings': ['No training data found in AOI']
                        }
                    }
                
                logger.info(f"Features to convert: {len(features)}")
                
                data = []
                for f in features:
                    try:
                        geom = shape(f['geometry'])
                        props = f['properties']
                        props['geometry'] = geom
                        data.append(props)
                    except Exception as geom_error:
                        logger.warning(f"Error processing feature geometry: {geom_error}")
                        continue

                logger.info(f"Successfully processed {len(data)} features")
                training_gdf = gpd.GeoDataFrame(data, geometry='geometry', crs='EPSG:4326')
                
                # Log class field info
                if 'kelas' in training_gdf.columns:
                    unique_classes = training_gdf['kelas'].unique() # type: ignore
                    logger.info(f"Unique classes in training data: {unique_classes}")
                    logger.info(f"Class counts: {training_gdf['kelas'].value_counts().to_dict()}")
                else:
                    logger.warning("'kelas' field not found in training data")
                    logger.info(f"Available columns: {training_gdf.columns.tolist()}")

                return {
                    'training_data': training_gdf,
                    'landcover_df': landcover_df,
                    'class_field': 'kelas',
                    'aoi_geometry': aoi_geometry,
                    'validation_results': {
                        'total_points': len(training_gdf),
                        'valid_points': len(training_gdf),
                        'points_after_class_filter': len(training_gdf),
                        'invalid_classes': [],
                        'outside_aoi': [],
                        'insufficient_samples': [],
                        'warnings': []
                    }
                }
            elif training_shp_path:
                logger.info(f"Loading training data from shapefile: {training_shp_path}")
                training_gdf = gpd.read_file(training_shp_path)
                if training_gdf.crs is None:
                    logger.warning("Shapefile has no CRS defined; assuming EPSG:4326")
                    training_gdf = training_gdf.set_crs('EPSG:4326')
                elif str(training_gdf.crs).upper() != 'EPSG:4326':
                    logger.info(f"Reprojecting training shapefile from {training_gdf.crs} to EPSG:4326")
                    training_gdf = training_gdf.to_crs('EPSG:4326')
                
                total_points = len(training_gdf)
                warnings_list = []
                if aoi_geometry is not None:
                    training_gdf = _filter_gdf_by_aoi(training_gdf, aoi_geometry)
                    logger.info(f"Shapefile AOI filtering: {total_points} -> {len(training_gdf)} features")
                    if len(training_gdf) == 0:
                        logger.warning("AOI filtering resulted in 0 features inside the provided AOI")
                        warnings_list.append('No training data found in AOI')
                
                # Log class field info
                if 'kelas' in training_gdf.columns:
                    unique_classes = training_gdf['kelas'].unique()
                    logger.info(f"Unique classes in training data: {unique_classes}")
                    logger.info(f"Class counts: {training_gdf['kelas'].value_counts().to_dict()}")
                else:
                    logger.warning("'kelas' field not found in training data")
                    logger.info(f"Available columns: {training_gdf.columns.tolist()}")
                
                return {
                    'training_data': training_gdf,
                    'landcover_df': landcover_df,
                    'class_field': 'kelas',
                    'aoi_geometry': aoi_geometry,
                    'validation_results': {
                        'total_points': total_points,
                        'valid_points': len(training_gdf),
                        'points_after_class_filter': len(training_gdf),
                        'invalid_classes': [],
                        'outside_aoi': [],
                        'insufficient_samples': [],
                        'warnings': warnings_list
                    }
                }
            else:
                raise ValueError("Either training_ee_path or training_shp_path must be provided")
                
        except Exception as e:
            logger.error(f"Error loading training data: {str(e)}")
            import traceback
            logger.error(f"Full traceback: {traceback.format_exc()}")
            if raise_on_error:
                raise
            return {
                'training_data': None,
                'landcover_df': landcover_df,
                'class_field': 'kelas',
                'aoi_geometry': aoi_geometry,
                'validation_results': {
                    'total_points': 0,
                    'valid_points': 0,
                    'points_after_class_filter': 0,
                    'invalid_classes': [],
                    'outside_aoi': [],
                    'insufficient_samples': [],
                    'warnings': [str(e)]
                }
            }
    
    @staticmethod
    def SetClassField(train_data_dict, class_field):
        """Set the class field for training data."""
        if train_data_dict and 'training_data' in train_data_dict:
            train_data_dict['class_field'] = class_field
        return train_data_dict
    
    @staticmethod
    def ValidClass(train_data_dict, use_class_ids=False):
        """Validate classes in training data."""
        if train_data_dict and train_data_dict.get('training_data') is not None:
            training_data = train_data_dict['training_data']
            class_field = train_data_dict.get('class_field', 'kelas')
            landcover_df = train_data_dict.get('landcover_df')
            
            logger.info(f"Validating classes with use_class_ids={use_class_ids}")
            logger.info(f"Class field: {class_field}")
            logger.info(f"Training data type: {type(training_data)}")
            
            if landcover_df is not None:
                logger.info(f"Landcover DF columns: {landcover_df.columns.tolist()}")
                if use_class_ids and 'ID' in landcover_df.columns:
                    logger.info(f"Valid IDs in landcover_df: {landcover_df['ID'].tolist()}")
                elif 'LULC_Type' in landcover_df.columns:
                    logger.info(f"Valid LULC_Types in landcover_df: {landcover_df['LULC_Type'].tolist()}")
            
            valid_classes = []
            invalid_classes = []
            
            if isinstance(training_data, gpd.GeoDataFrame):
                logger.info(f"Processing GeoDataFrame with {len(training_data)} features")
                if class_field in training_data.columns:
                    classes = training_data[class_field].unique()
                    logger.info(f"Unique classes in training data: {classes}")
                    
                    for cls in classes:
                        if pd.isna(cls):
                            continue
                        if use_class_ids:
                            if landcover_df is not None and cls in landcover_df['ID'].values:
                                valid_classes.append(cls)
                                logger.info(f"Valid class ID: {cls}")
                            else:
                                invalid_classes.append(cls)
                                logger.warning(f"Invalid class ID: {cls}")
                        else:
                            if landcover_df is not None and cls in landcover_df['LULC_Type'].values:
                                valid_classes.append(cls)
                                logger.info(f"Valid class type: {cls}")
                            else:
                                invalid_classes.append(cls)
                                logger.warning(f"Invalid class type: {cls}")
                    
                    logger.info(f"Valid classes: {valid_classes}")
                    logger.info(f"Invalid classes: {invalid_classes}")
                    
                    filtered_data = training_data[training_data[class_field].isin(valid_classes)]
                    logger.info(f"Features after class validation: {len(filtered_data)}")
                    
                    train_data_dict['training_data'] = filtered_data
                    train_data_dict['validation_results']['points_after_class_filter'] = len(filtered_data)
                    train_data_dict['validation_results']['invalid_classes'] = invalid_classes
                else:
                    logger.error(f"Class field '{class_field}' not found in training data columns: {training_data.columns.tolist()}")
            
            elif isinstance(training_data, ee.FeatureCollection):
                logger.info("Processing Earth Engine FeatureCollection")
                # Filter non-null first
                non_null_fc = training_data.filter(ee.Filter.notNull([class_field]))
                # Get distinct classes
                classes = non_null_fc.aggregate_array(class_field).distinct().getInfo() or []
                logger.info(f"Unique classes in EE FeatureCollection: {classes}")
                
                for cls in classes:
                    if use_class_ids:
                        if landcover_df is not None and 'ID' in landcover_df.columns and cls in landcover_df['ID'].values.tolist():
                            valid_classes.append(cls)
                        else:
                            invalid_classes.append(cls)
                    else:
                        if landcover_df is not None and 'LULC_Type' in landcover_df.columns and cls in landcover_df['LULC_Type'].values.tolist():
                            valid_classes.append(cls)
                        else:
                            invalid_classes.append(cls)
                
                logger.info(f"Valid classes: {valid_classes}")
                logger.info(f"Invalid classes: {invalid_classes}")
                
                # Filter to valid classes
                if valid_classes:
                    filter_valid = ee.Filter.inList(class_field, valid_classes)
                    filtered_fc = non_null_fc.filter(filter_valid)
                else:
                    filtered_fc = ee.FeatureCollection([])
                
                filtered_count = filtered_fc.size().getInfo()
                logger.info(f"Features after class validation: {filtered_count}")
                
                train_data_dict['training_data'] = filtered_fc
                train_data_dict['validation_results']['points_after_class_filter'] = filtered_count
                train_data_dict['validation_results']['invalid_classes'] = invalid_classes
        
        return train_data_dict
    
    @staticmethod
    def CheckSufficiency(train_data_dict, min_samples=20):
        """Check if there are sufficient samples per class."""
        if train_data_dict and train_data_dict.get('training_data') is not None:
            training_data = train_data_dict['training_data']
            class_field = train_data_dict.get('class_field', 'kelas')
            
            if class_field in training_data.columns:
                class_counts = training_data[class_field].value_counts()
                insufficient_classes = class_counts[class_counts < min_samples].index.tolist()
                train_data_dict['validation_results']['insufficient_samples'] = insufficient_classes
        
        return train_data_dict
    
    @staticmethod
    def FilterTrainAoi(train_data_dict):
        """Filter training data by AOI."""
        if train_data_dict and train_data_dict.get('training_data') is not None:
            # Simplified AOI filtering
            training_data = train_data_dict['training_data']
            aoi_geometry = train_data_dict.get('aoi_geometry')
            
            if aoi_geometry is not None and hasattr(aoi_geometry, 'geometry'):
                # Perform spatial filter (simplified)
                try:
                    # Ensure both GeoDataFrames have the same CRS
                    if training_data.crs != aoi_geometry.crs:
                        logger.info(f"Reprojecting training data from {training_data.crs} to {aoi_geometry.crs}")
                        training_data = training_data.to_crs(aoi_geometry.crs)
                    
                    # Use 'intersects' instead of 'within' to catch polygons that overlap with AOI
                    # This is more appropriate for polygon training data
                    filtered_data = gpd.sjoin(training_data, aoi_geometry, how='inner', predicate='intersects')
                    
                    # Remove duplicate columns from the join (index_right, etc.)
                    cols_to_keep = [col for col in filtered_data.columns if not col.startswith('index_')]
                    if 'index_right' in filtered_data.columns:
                        cols_to_keep = [col for col in cols_to_keep if col != 'index_right']
                    filtered_data = filtered_data[cols_to_keep]
                    
                    # Remove duplicate rows that may result from multiple AOI polygons
                    filtered_data = filtered_data.drop_duplicates()
                    
                    logger.info(f"AOI filtering: {len(training_data)} -> {len(filtered_data)} features")
                    
                    train_data_dict['training_data'] = filtered_data
                    train_data_dict['validation_results']['valid_points'] = len(filtered_data)
                except Exception as e:
                    logger.warning(f"AOI filtering failed: {str(e)}")
                    # If filtering fails, keep original data
                    train_data_dict['validation_results']['valid_points'] = len(training_data)
                    train_data_dict['validation_results']['warnings'].append(f"AOI filtering skipped: {str(e)}")
        
        return train_data_dict
    
    @staticmethod
    def TrainDataRaw(training_data, landcover_df, class_field):
        """Create raw training data summary."""
        if training_data is None or training_data.empty:
            return pd.DataFrame(), 0, pd.DataFrame()
        
        try:
            # Create summary table
            summary_data = []
            total_samples = len(training_data)
            
            if class_field in training_data.columns:
                class_counts = training_data[class_field].value_counts()
                
                # Create mapping from ID to LULC_Type
                id_to_lulc_type = {}
                if landcover_df is not None and 'ID' in landcover_df.columns and 'LULC_Type' in landcover_df.columns:
                    id_to_lulc_type = dict(zip(landcover_df['ID'], landcover_df['LULC_Type']))
                
                for class_id, count in class_counts.items():
                    percentage = (count / total_samples * 100) if total_samples > 0 else 0
                    
                    # Map ID to LULC_Type name if available
                    if class_id in id_to_lulc_type:
                        lulc_class_name = id_to_lulc_type[class_id]
                    else:
                        lulc_class_name = str(class_id)  # Fallback to ID if mapping not found
                    
                    summary_data.append({
                        'ID': class_id,
                        'LULC_class': lulc_class_name,
                        'Sample_Count': count,
                        'Percentage': percentage
                    })
            
            summary_df = pd.DataFrame(summary_data)
            
            # Create insufficient samples table
            insufficient_data = []
            for _, row in summary_df.iterrows():
                if row['Sample_Count'] < 20:
                    insufficient_data.append({
                        'ID': row['ID'],
                        'LULC_class': row['LULC_class'],
                        'Sample_Count': row['Sample_Count'],
                        'Needed': 20 - row['Sample_Count'],
                        'Percentage': row['Percentage'],
                        'Status': 'Insufficient' if row['Sample_Count'] > 0 else 'No Samples'
                    })
            
            insufficient_df = pd.DataFrame(insufficient_data)
            
            return summary_df, total_samples, insufficient_df
            
        except Exception as e:
            logger.error(f"Error creating training data summary: {str(e)}")
            return pd.DataFrame(), 0, pd.DataFrame()

    @staticmethod
    def LoadMultitemporalTrainData(
        training_sources: Dict[str, Any],
        landcover_df: Optional[pd.DataFrame],
        aoi_geometry: Any = None,
        period_order: Optional[List[str]] = None,
        reference_period: str = 'baseline',
        class_field: Optional[Union[str, Dict[str, str]]] = None,
        use_class_ids: bool = True,
        min_samples: int = 20,
        class_name_field: Optional[Union[str, Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Load and validate training data across multitemporal periods against a
        shared classification scheme, routing the workflow to either:

        - ``'model_transfer'`` when only ``reference_period`` has training data
        - ``'batch'`` when every period in ``period_order`` has training data

        Parameters
        ----------
        training_sources : dict[str, Any]
            Mapping ``{period_label: source}`` where each source may be:
            - ``str`` path to a shapefile (`.shp`) or Earth Engine FeatureCollection asset (`users/` / `projects/`),
            - ``geopandas.GeoDataFrame``,
            - ``ee.FeatureCollection``, or
            - ``None`` (no training data for that period).
        landcover_df : pandas.DataFrame or None
            Shared classification scheme DataFrame containing `'ID'` (when ``use_class_ids=True``)
            and/or `'LULC_Type'` / `'Class Name'`.
        aoi_geometry : Any, optional
            Area of interest (`GeoDataFrame`, Shapely geometry, or `ee.Geometry`).
        period_order : list[str], optional
            Ordered list of all mapping period labels. Defaults to ``list(training_sources.keys())``.
        reference_period : str, default='baseline'
            Reference period label used as the training source in Model Transfer mode.
        class_field : str, optional
            Column/property containing class labels. Auto-detects `'class_id'` or `'kelas'`
            for GeoDataFrames when omitted, defaulting to `'kelas'`.
        use_class_ids : bool, default=True
            Validate class labels against ``landcover_df['ID']`` when True.
        min_samples : int, default=20
            Minimum sample count per class for sufficiency warnings.

        Returns
        -------
        dict
            ``{'mode', 'reference_period', 'period_order', 'provided_periods',
            'training_by_period', 'validation_summary'}``.
        """
        if not isinstance(training_sources, dict) or not training_sources:
            raise ValueError("training_sources must be a non-empty dictionary keyed by period label.")

        if period_order is None:
            period_order = list(training_sources.keys())
        else:
            period_order = list(period_order)

        if len(period_order) < 2:
            raise ValueError(
                f"Multitemporal training validation requires at least 2 periods, got {len(period_order)}."
            )

        unknown_keys = [k for k in training_sources.keys() if k not in period_order]
        if unknown_keys:
            raise ValueError(
                f"training_sources contains unknown period label(s) {unknown_keys}; "
                f"expected subset of {period_order}."
            )

        if reference_period not in period_order:
            raise ValueError(
                f"reference_period '{reference_period}' is not in period_order {period_order}."
            )

        def _is_non_empty_source(src: Any) -> bool:
            if src is None:
                return False
            if isinstance(src, gpd.GeoDataFrame):
                return not src.empty
            if isinstance(src, str):
                return bool(src.strip())
            return True

        provided_periods = [
            p for p in period_order if _is_non_empty_source(training_sources.get(p))
        ]

        if len(provided_periods) == 0:
            raise ValueError(
                f"No training data provided. Supply training data for '{reference_period}' "
                "(Model Transfer) or for all periods (Batch)."
            )
        elif len(provided_periods) == 1:
            if provided_periods[0] != reference_period:
                raise ValueError(
                    f"Single training dataset must belong to reference_period '{reference_period}', "
                    f"but was provided for '{provided_periods[0]}'."
                )
            mode = 'model_transfer'
        elif len(provided_periods) == len(period_order):
            mode = 'batch'
        else:
            missing = [p for p in period_order if p not in provided_periods]
            raise ValueError(
                f"Partial training data provided for {provided_periods}; missing periods {missing}. "
                f"Provide training data for '{reference_period}' only (Model Transfer) or all periods (Batch)."
            )

        training_by_period: Dict[str, Dict[str, Any]] = {}
        validation_summary: Dict[str, Dict[str, Any]] = {}
        field_mapping: Dict[str, Dict[str, Any]] = {}

        # Resolve canonical target class_field & optional class_name_field (anchored to reference_period)
        if isinstance(class_field, dict):
            canonical_class_field: Optional[str] = (
                class_field.get(reference_period)
                or next((v for v in class_field.values() if v), None)
            )
        else:
            canonical_class_field = class_field

        if isinstance(class_name_field, dict):
            canonical_name_field: Optional[str] = (
                class_name_field.get(reference_period)
                or next((v for v in class_name_field.values() if v), None)
            )
        else:
            canonical_name_field = class_name_field

        # Process reference_period first when canonical_class_field is None so non-reference periods align to it
        ordered_load = (
            [reference_period] + [p for p in provided_periods if p != reference_period]
            if reference_period in provided_periods
            else list(provided_periods)
        )

        for label in ordered_load:
            src = training_sources[label]
            explicit_period_field = (
                class_field.get(label) if isinstance(class_field, dict) else class_field
            )
            explicit_period_name_field = (
                class_name_field.get(label) if isinstance(class_name_field, dict) else class_name_field
            )
            auto_mapped = False
            available_props: Optional[List[str]] = None

            if isinstance(src, str):
                is_ee_asset = src.startswith(('users/', 'projects/'))
                train_dict = SyncTrainData.LoadTrainData(
                    landcover_df=landcover_df,
                    aoi_geometry=aoi_geometry,
                    training_shp_path=None if is_ee_asset else src,
                    training_ee_path=src if is_ee_asset else None,
                    raise_on_error=True,
                )
                td_loaded = train_dict.get('training_data')
                if isinstance(td_loaded, gpd.GeoDataFrame):
                    available_props = list(td_loaded.columns)
                    target_src = explicit_period_field or canonical_class_field
                    if target_src and target_src in td_loaded.columns:
                        src_field = target_src
                    elif target_src and target_src not in td_loaded.columns:
                        detected = detect_matching_class_field(
                            td_loaded, landcover_df, use_class_ids=use_class_ids
                        )
                        if detected is None:
                            raise ValueError(
                                f"class_field '{target_src}' not found in training data for period '{label}'. "
                                f"Available columns: {available_props}"
                            )
                        logger.warning(
                            f"Period '{label}' is missing class_field '{target_src}'; "
                            f"auto-mapped '{detected}' -> '{canonical_class_field or detected}'."
                        )
                        src_field = detected
                        auto_mapped = True
                    else:
                        detected = detect_matching_class_field(
                            td_loaded, landcover_df, use_class_ids=use_class_ids
                        )
                        src_field = detected or (
                            'class_id' if 'class_id' in td_loaded.columns else 'kelas'
                        )
                    if canonical_class_field is None:
                        canonical_class_field = src_field
                    train_dict['training_data'] = normalize_class_properties(
                        td_loaded,
                        src_field=src_field,
                        canonical_field=canonical_class_field,
                        use_class_ids=use_class_ids,
                        src_name_field=explicit_period_name_field,
                        canonical_name_field=canonical_name_field,
                        landcover_df=landcover_df,
                        available_props=available_props,
                    )
                    train_dict['class_field'] = canonical_class_field
                    resolved_src_field = src_field
                else:
                    resolved_src_field = explicit_period_field or canonical_class_field or 'kelas'
            elif isinstance(src, gpd.GeoDataFrame):
                gdf_copy = src.copy()
                if gdf_copy.crs is None:
                    gdf_copy = gdf_copy.set_crs('EPSG:4326')
                elif str(gdf_copy.crs).upper() != 'EPSG:4326':
                    gdf_copy = gdf_copy.to_crs('EPSG:4326')
                available_props = list(gdf_copy.columns)

                target_src = explicit_period_field or canonical_class_field
                if target_src is not None:
                    if target_src in gdf_copy.columns:
                        src_field = target_src
                    else:
                        detected = detect_matching_class_field(
                            gdf_copy, landcover_df, use_class_ids=use_class_ids
                        )
                        if detected is None:
                            raise ValueError(
                                f"class_field '{target_src}' not found in GeoDataFrame for period '{label}'. "
                                f"Available columns: {available_props}"
                            )
                        logger.warning(
                            f"Period '{label}' is missing class_field '{target_src}'; "
                            f"auto-mapped '{detected}' -> '{canonical_class_field or detected}'."
                        )
                        src_field = detected
                        auto_mapped = True
                else:
                    if 'class_id' in gdf_copy.columns:
                        src_field = 'class_id'
                    elif 'kelas' in gdf_copy.columns:
                        src_field = 'kelas'
                    else:
                        detected = detect_matching_class_field(
                            gdf_copy, landcover_df, use_class_ids=use_class_ids
                        )
                        src_field = detected or 'kelas'

                if canonical_class_field is None:
                    canonical_class_field = src_field

                gdf_copy = normalize_class_properties(
                    gdf_copy,
                    src_field=src_field,
                    canonical_field=canonical_class_field,
                    use_class_ids=use_class_ids,
                    src_name_field=explicit_period_name_field,
                    canonical_name_field=canonical_name_field,
                    landcover_df=landcover_df,
                    available_props=available_props,
                )
                resolved_src_field = src_field

                train_dict = {
                    'training_data': gdf_copy,
                    'landcover_df': landcover_df,
                    'class_field': canonical_class_field,
                    'validation_results': {
                        'total_points': len(gdf_copy),
                        'valid_points': len(gdf_copy),
                        'points_after_class_filter': len(gdf_copy),
                        'invalid_classes': [],
                        'outside_aoi': [],
                        'insufficient_samples': [],
                        'warnings': [],
                    },
                }
            elif isinstance(src, ee.FeatureCollection):
                fc = src
                # Filter by AOI bounds if AOI is provided
                if aoi_geometry is not None:
                    ee_geom = _aoi_to_ee_geometry(aoi_geometry)
                    if ee_geom is not None:
                        fc = fc.filterBounds(ee_geom)

                fc_size = fc.size().getInfo()
                warnings_list = []
                if fc_size == 0:
                    logger.warning(f"EE FeatureCollection for period '{label}' has 0 features after AOI filter")
                    resolved_src_field = explicit_period_field or canonical_class_field or 'class_id'
                    if canonical_class_field is None:
                        canonical_class_field = resolved_src_field
                    warnings_list.append('No training data found in AOI')
                else:
                    props = list(fc.first().propertyNames().getInfo() or [])
                    available_props = props
                    target_src = explicit_period_field or canonical_class_field
                    if target_src is not None:
                        if target_src in props:
                            src_field = target_src
                        else:
                            detected = detect_matching_class_field(
                                fc, landcover_df, use_class_ids=use_class_ids, available_props=props
                            )
                            if detected is None:
                                raise ValueError(
                                    f"class_field '{target_src}' not found in EE FeatureCollection for period '{label}'. "
                                    f"Available properties: {props}"
                                )
                            logger.warning(
                                f"Period '{label}' is missing class_field '{target_src}'; "
                                f"auto-mapped '{detected}' -> '{canonical_class_field or detected}'."
                            )
                            src_field = detected
                            auto_mapped = True
                    else:
                        src_field = next(
                            (c for c in ('class_id', 'ID_Kelas', 'kelas', 'ID') if c in props),
                            None,
                        )
                        if src_field is None:
                            detected = detect_matching_class_field(
                                fc, landcover_df, use_class_ids=use_class_ids, available_props=props
                            )
                            src_field = detected or 'class_id'

                    if canonical_class_field is None:
                        canonical_class_field = src_field

                    fc = normalize_class_properties(
                        fc,
                        src_field=src_field,
                        canonical_field=canonical_class_field,
                        use_class_ids=use_class_ids,
                        src_name_field=explicit_period_name_field,
                        canonical_name_field=canonical_name_field,
                        landcover_df=landcover_df,
                        available_props=props,
                    )
                    resolved_src_field = src_field

                train_dict = {
                    'training_data': fc,
                    'landcover_df': landcover_df,
                    'class_field': canonical_class_field,
                    'validation_results': {
                        'total_points': fc_size,
                        'valid_points': fc_size,
                        'points_after_class_filter': fc_size,
                        'invalid_classes': [],
                        'outside_aoi': [],
                        'insufficient_samples': [],
                        'warnings': warnings_list,
                    },
                }
            else:
                raise ValueError(
                    f"Unsupported training source type for period '{label}': {type(src).__name__}"
                )

            if canonical_class_field is not None:
                train_dict = SyncTrainData.SetClassField(train_dict, canonical_class_field)

            if aoi_geometry is not None:
                train_dict['aoi_geometry'] = aoi_geometry
                if isinstance(train_dict.get('training_data'), gpd.GeoDataFrame) and isinstance(
                    aoi_geometry, gpd.GeoDataFrame
                ):
                    train_dict = SyncTrainData.FilterTrainAoi(train_dict)

            if landcover_df is not None:
                train_dict = SyncTrainData.ValidClass(train_dict, use_class_ids=use_class_ids)

            # CheckSufficiency expects DataFrame-like .columns; handle FeatureCollection safely
            td_obj = train_dict.get('training_data')
            if isinstance(td_obj, gpd.GeoDataFrame):
                train_dict = SyncTrainData.CheckSufficiency(train_dict, min_samples=min_samples)
            elif isinstance(td_obj, ee.FeatureCollection):
                cf = train_dict.get('class_field', 'class_id')
                hist = td_obj.aggregate_histogram(cf).getInfo() or {}
                insufficient = [
                    k for k, v in hist.items() if int(v) < min_samples
                ]
                train_dict['validation_results']['insufficient_samples'] = insufficient

            training_by_period[label] = train_dict
            validation_summary[label] = train_dict['validation_results']
            field_mapping[label] = {
                'source_class_field': resolved_src_field,
                'canonical_class_field': canonical_class_field,
                'auto_mapped': auto_mapped,
            }

        # Preserve chronological period_order keys in returned dicts
        training_by_period = {p: training_by_period[p] for p in provided_periods}
        validation_summary = {p: validation_summary[p] for p in provided_periods}
        field_mapping = {p: field_mapping[p] for p in provided_periods}

        return {
            'mode': mode,
            'reference_period': reference_period,
            'period_order': period_order,
            'provided_periods': provided_periods,
            'canonical_class_field': canonical_class_field,
            'field_mapping': field_mapping,
            'training_by_period': training_by_period,
            'validation_summary': validation_summary,
        }

class SplitTrainData:
    """Data splitting functionality."""
    
    @staticmethod
    def SplitProcess(train_data, TrainSplitPct=0.7, random_state=123):
        """Split training data into train and validation sets."""
        try:
            if train_data is None or train_data.empty:
                return gpd.GeoDataFrame(), gpd.GeoDataFrame()
            
            # Simple train/validation split
            from sklearn.model_selection import train_test_split
            
            if hasattr(train_data, 'index'):
                stratify_col = None
                if 'kelas' in train_data.columns:
                    candidate = train_data['kelas']
                    counts = candidate.value_counts(dropna=False)
                    if not candidate.isna().any() and len(counts) >= 2 and counts.min() >= 2:
                        stratify_col = candidate
                    else:
                        logger.warning(
                            "Skipping stratified split: 'kelas' contains NaNs, fewer than 2 classes, "
                            "or a class with fewer than 2 samples."
                        )

                # For GeoDataFrames, split by index to maintain spatial relationships
                try:
                    train_indices, val_indices = train_test_split(
                        train_data.index,
                        train_size=TrainSplitPct,
                        random_state=random_state,
                        stratify=stratify_col,
                    )
                except ValueError as strat_err:
                    if stratify_col is not None:
                        logger.warning(
                            f"Stratified split failed ({strat_err}); falling back to unstratified split."
                        )
                        train_indices, val_indices = train_test_split(
                            train_data.index,
                            train_size=TrainSplitPct,
                            random_state=random_state,
                            stratify=None,
                        )
                    else:
                        raise
                train_split = train_data.loc[train_indices].copy()
                val_split = train_data.loc[val_indices].copy()
                return train_split, val_split
            else:
                return gpd.GeoDataFrame(), gpd.GeoDataFrame()
            
        except Exception as e:
            logger.error(f"Error splitting training data: {str(e)}")
            return gpd.GeoDataFrame(), gpd.GeoDataFrame()
