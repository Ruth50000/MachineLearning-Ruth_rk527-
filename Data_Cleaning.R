# PREDICTING OBESITY LEVELS FROM LIFESTYLE FACTORS
# Objective: Classify an individual's obesity level (7 categories) using
# eating habits, physical activity, and daily lifestyle factors.

# Load required packages
library(janitor)
library(dplyr)
library(tidyverse)
library(ggplot2)
library(caret)

# ---------------------------------------------------------
# 1. IMPORT DATA & DATA QUALITY CHECKS
# ---------------------------------------------------------

# Import the dataset (header = TRUE specifies variable names in row 1)
obesity <- read.csv(
  "Obesity Data Set.csv",
  header = TRUE
)

# Check original dimensions (Should be 2,111 observations and 17 variables)
dim(obesity)

# Examine structure and raw data types of each variable
str(obesity)

# Check for missing observations in each variable
colSums(is.na(obesity))

# Count exact duplicate rows
sum(duplicated(obesity))

# Display duplicated observations so they can be inspected
get_dupes(obesity)

# Remove exact duplicate rows (repeated records rather than unique individuals)
obesity <- distinct(obesity)

# Confirm the new dimensions after duplicate removal (Should be 2,087 rows, 17 columns)
dim(obesity)

# Confirm that zero duplicate rows remain
sum(duplicated(obesity))

