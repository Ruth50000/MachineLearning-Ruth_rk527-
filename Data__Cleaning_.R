#PREDICTING OBESITY LEVELS FROM LIFESTYLE FACTORS
#Objective: Classify an individual's obesity level using
#Data set: Obesity Data set
#Data set original location: The data set was retrieved from UC Irvine Machine Learning Repository
#eating habits, physical activity, and other lifestyle factors.

#install.packages(c("Janitor", "dplyr","tidyverse", "caret", "rpart", "rpart.plot", "randomForest", "e1071", "nnet"))# Load required packages
library(dplyr)        # Data cleaning
library(tidyverse)    # Data Manipulation
library(ggplot2)      # Data visualisation and plots
library(caret)        # Data splitting, cross-validation, and model evaluation
library(rpart)        # Classification and Regression Trees (CART) modelling
library(rpart.plot)   # Visualising decision tree structures
library(randomForest) # Random Forest classification modelling
library(nnet)         # For neural network models



#IMPORT DATA & DATA QUALITY CHECKS
#Import the dataset (header = TRUE specifies variable names in row 1)
obesity <- read.csv(
  "Obesity Data Set.csv",
  header = TRUE
)
#Check dimensions of the dataset
dim(obesity)
#Examine the structure and data types of each variable
str(obesity)
#Check for missing observations
colSums(is.na(obesity))
#Count exact duplicate rows
sum(duplicated(obesity))
#Display duplicated observations 
get_dupes(obesity)
#Remove exact duplicate rows (repeated records rather than unique individuals)
obesity <- distinct(obesity)
#Confirm the new dimensions after duplicate removal
dim(obesity)
#Confirm duplicates have been removed.# Through data cleaning, 24 exact duplicate rows across all 17 variables were identified. 
#As the dataset does not contain unique respondent IDs and includes both survey responses and synthetically generated data according to the UC Irvine Machine Learning Repository, 
#These duplicates may represent repeated entries or redundant synthetic records. I therefore removed the 24 duplicate rows, reducing the dataset from 2,111 to 2,087 observations. 
#This helps prevent identical records from appearing in both the training and test sets, which could otherwise lead to inacurrate assessment of model performance.
sum(duplicated(obesity))

