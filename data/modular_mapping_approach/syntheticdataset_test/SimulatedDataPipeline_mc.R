library(dplyr)

# 1. General settings ------------------------------------------------------------------

# number of synthetic observations to generate (before QC)

n <- 750000

# Relative selection weights for each dominant land-cover class

DOMINANT_WEIGHTS <- c(
  tree      = 1,
  palm      = 1,
  grass     = 1,
  waterbody = 1,
  builtup   = 1,
  baresoil  = 1
)

# 2. Define primitive value types ------------------------------------------------------------------

# Binary variables
BooleanPrimitive <- c(0, 1)

# Vegetation height integer value from 0 to 50 metres
VegetationHeightPrimitive <- 0:50

# Vegetation canopy cover 0 to 1 in steps of 0.01
CanopyCoverPrimitive <- (0:100) / 100

# Elevation (metres)
# ElevationPrimitive <- 0:5000

# # Categorical variable
# PlantSpreadingPrimitive <- c("unevenlySpread", "regularRows")

Variables <- list(
  
  # waterbody_dominance = BooleanPrimitive,
  # builtup_dominance = BooleanPrimitive,
  # baresoil_dominance = BooleanPrimitive,
  # grass_dominance = BooleanPrimitive,
  # palm_dominance = BooleanPrimitive,
  # tree_dominance = BooleanPrimitive,
  aquaculture_presence = BooleanPrimitive,
  mining_presence = BooleanPrimitive,
  
  vegetation_height = VegetationHeightPrimitive,
  
  agricultural_activity_presence = BooleanPrimitive,
  mangrove_presence = BooleanPrimitive,
  rubber_presence = BooleanPrimitive,
  # other_species_presence = BooleanPrimitive,
  coffee_presence = BooleanPrimitive,
  cacao_presence = BooleanPrimitive,
  oilpalm_presence = BooleanPrimitive,
  coconut_presence = BooleanPrimitive,
  paddy_presence = BooleanPrimitive,
  timber_extraction = BooleanPrimitive,
  
  vegetation_canopy_cover = CanopyCoverPrimitive,
  
  # elevation = ElevationPrimitive,
  
  road_presence = BooleanPrimitive,
  wetland_presence = BooleanPrimitive
  # plant_horizonal_spreading = PlantSpreadingPrimitive
)

# 3. Generate synthetic observations ------------------------------------------------------------------

set.seed(123)

# sample independently from each variable's possible values
SyntheticData <- data.frame(
  id = seq_len(n),
  lapply(
    Variables,
    function(x) {
      x[sample.int(length(x), size = n, replace = TRUE)]
    }
  ),
  check.names = FALSE
)
# 4. Generate land-cover proportions --------------------------------------------------

types <- names(DOMINANT_WEIGHTS)
k <- length(types)

# Initialise proportion matrix
proportions <- matrix(0, n, k,
                      dimnames = list(NULL, paste0(types, "_proportion")))

# Randomly assign one class to receive more than 50%
dominant <- sample(seq_len(k), n, replace = TRUE,
                   prob = DOMINANT_WEIGHTS)

# Generate dominant proportions between 0.5 and 1
p_dom <- 0.5 + 0.5 * runif(n)

# Distribute the remaining proportion among the other classes
for (j in seq_len(k)) {
  idx <- which(dominant == j)
  if (length(idx) == 0) next
  
  g <- matrix(rgamma(length(idx) * (k - 1), shape = 1),
              nrow = length(idx))
  
  proportions[idx, j] <- p_dom[idx]
  proportions[idx, -j] <- g / rowSums(g) * (1 - p_dom[idx])
}

# Derive dominance from proportions

dominance <- 1L * (proportions > 0.5)
colnames(dominance) <- paste0(types, "_dominance")
dominance_cols <- colnames(dominance)

# Append proportions and dominance indicators to dataset
SyntheticData <- bind_cols(
  SyntheticData,
  as.data.frame(proportions),
  as.data.frame(dominance)
)
summary(SyntheticData)

# 5. Apply primitive consistency criteria --------------------------------------------------

# QC1: canopy cover > 0.5 with baresoil, builtup or waterbody dominance
# QC2: mangrove_presence = 1 but wetland_presence = 0
# QC3: aquaculture_presence = 1 but waterbody_dominance = 0
# QC4: vegetation_height < 3 but tree_dominance = 1
# QC5: vegetation_canopy_cover = 1 but mining_presence = 1
# QC6: vegetation_canopy_cover = 1 but road_presence = 1


SyntheticData <- SyntheticData %>%
  mutate(
    qc_fail_1 = vegetation_canopy_cover > 0.5 &
      (baresoil_dominance == 1 | builtup_dominance == 1 |
         waterbody_dominance == 1),
    qc_fail_2 = mangrove_presence == 1 & wetland_presence == 0,
    # qc_fail_3 = aquaculture_presence == 1 & waterbody_dominance == 0,
    # qc_fail_4 = vegetation_height < 3 & tree_dominance == 1,
    qc_fail_5 = vegetation_canopy_cover == 1 & mining_presence == 1,
    qc_fail_6 = vegetation_canopy_cover == 1 & road_presence == 1
  )

# QC summary
qc_cols <- grep("^qc_fail_", names(SyntheticData), value = TRUE)

qc_summary <- data.frame(
  condition = qc_cols,
  rows_flagged = colSums(SyntheticData[qc_cols])
)

print(qc_summary)

# Remove every row flagged by at least one rule, then drop helper columns
n_before <- nrow(SyntheticData)

SyntheticData <- SyntheticData %>%
  filter(!if_any(starts_with("qc_fail_"))) %>%
  select(-starts_with("qc_fail_"))

n_after <- nrow(SyntheticData)
cat("Rows before QC:", n_before, "\n")
cat("Rows removed  :", n_before - n_after, "\n")
cat("Rows remaining:", n_after, "\n")

# Optional: final check ------------------------------------------------------------------

stopifnot(
  all(rowSums(SyntheticData[, dominance_cols]) <= 1),
  !any(SyntheticData$vegetation_canopy_cover > 0.5 &
         (SyntheticData$baresoil_dominance == 1 |
            SyntheticData$builtup_dominance == 1 |
            SyntheticData$waterbody_dominance == 1)),
  !any(SyntheticData$mangrove_presence == 1 & SyntheticData$wetland_presence == 0),
  # !any(SyntheticData$aquaculture_presence == 1 & SyntheticData$waterbody_dominance == 0),
  # !any(SyntheticData$vegetation_height < 3 & SyntheticData$tree_dominance == 1),
  !any(SyntheticData$vegetation_canopy_cover == 1 & SyntheticData$mining_presence == 1),
  !any(SyntheticData$vegetation_canopy_cover == 1 & SyntheticData$road_presence == 1),
  # dominance flags must agree with the proportions
  all((SyntheticData$tree_proportion > 0.5)  == (SyntheticData$tree_dominance == 1)),
  all((SyntheticData$palm_proportion > 0.5)  == (SyntheticData$palm_dominance == 1)),
  all((SyntheticData$grass_proportion > 0.5) == (SyntheticData$grass_dominance == 1)),
  all((SyntheticData$waterbody_proportion > 0.5) == (SyntheticData$waterbody_dominance == 1)),
  all((SyntheticData$builtup_proportion > 0.5)   == (SyntheticData$builtup_dominance == 1)),
  all((SyntheticData$baresoil_proportion > 0.5)  == (SyntheticData$baresoil_dominance == 1))
)
print("All QC checks PASSED")

# Share of each dominant type in the final data
cat("\nDominant type share after QC (%):\n")
print(round(100 * colMeans(SyntheticData[, dominance_cols]), 1))

# Save -----------------------------------------------------------------

write.csv(SyntheticData, "synthetic_monte_carlo_v5.csv", row.names = FALSE)