#PREDICTING OBESITY LEVELS FROM LIFESTYLE FACTORS
#Objective: Classify an individual's obesity level using
#Data set: Obesity Data set
#Data set original location: The data set was retrieved from UC Irvine Machine Learning Repository
#eating habits, physical activity, and other lifestyle factors.

install.packages(c("Janitor", "dplyr","tidyverse", "caret", "rpart", "rpart.plot", "randomForest", "e1071", "nnet","RSNNS")) # Load required packages
library(dplyr)        # Data cleaning
library(tidyverse)    # Data Manipulation
library(ggplot2)      # Data visualisation and plots
library(caret)        # Data splitting, cross-validation, and model evaluation
library(rpart)        # Classification and Regression Trees (CART) modelling
library(rpart.plot)   # Visualising decision tree structures
library(randomForest) # Random Forest classification modelling
library(nnet)         # For neural network models
library(RSNNS)        #For multi layer deep learning models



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

#CONVERT CATEGORICAL VARIABLES TO FACTORS
#Convert binary categorical predictors into factors
obesity$Gender <- factor(obesity$Gender)
obesity$family_history_with_overweight <- factor(obesity$family_history_with_overweight)
obesity$FAVC <- factor(obesity$FAVC)
obesity$SMOKE <- factor(obesity$SMOKE)
obesity$SCC <- factor(obesity$SCC)
obesity$MTRANS <- factor(obesity$MTRANS)

#Convert ordinal predictors into ordered factors (lowest to highest frequency)
obesity$CAEC <- factor(
  obesity$CAEC,
  levels = c("no", "Sometimes", "Frequently", "Always")
)

obesity$CALC <- factor(
  obesity$CALC,
  levels = c("no", "Sometimes", "Frequently", "Always")
)

#Convert the target variable into an ordered factor (lowest to highest weight status)
obesity$NObeyesdad <- factor(
  obesity$NObeyesdad,
  levels = c(
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III"
  )
)

#Examine the updated structure to confirm factor conversions
str(obesity)
#Check the unique categories of key categorical variables (confirming no NAs were created)
unique(obesity$NObeyesdad)
unique(obesity$CAEC)
unique(obesity$CALC)
unique(obesity$MTRANS)


#EXPLORATORY DATA ANALYSIS (EDA)
#Display summary statistics for all variables
summary(obesity)
#Examine the proportion of individuals in each obesity category (assessing class balance)
prop.table(table(obesity$NObeyesdad))
#Examine the distribution of key lifestyle categorical predictors
prop.table(table(obesity$family_history_with_overweight))
prop.table(table(obesity$FAVC))   # Frequent high-caloric food consumption
prop.table(table(obesity$CAEC))   # Eating food between meals (snacking)
prop.table(table(obesity$MTRANS)) # Primary mode of transportation
#Calculate proportions of obesity outcomes within family history status
prop.table(
  table(obesity$family_history_with_overweight, obesity$NObeyesdad),
  margin = 1
)

#Calculate the correlation between key continuous lifestyle variables
cor(
  obesity[, c("Age", "FCVC", "NCP", "CH2O", "FAF", "TUE")],
  method = "pearson"
)

#Plot 1: Distribution of Target Variable (Obesity Levels)
ggplot(
  obesity,
  aes(x = NObeyesdad, fill = NObeyesdad)
) +
  geom_bar() +
  coord_flip() +
  labs(
    title = "Distribution of Obesity Levels (n = 2,087)",
    x = "Obesity Level",
    y = "Number of Individuals"
  ) +
  theme_minimal() +
  theme(legend.position = "none")

#Plot 2: Obesity Level by Family History of Overweight (Proportional Stacked Bar)
ggplot(
  obesity,
  aes(x = family_history_with_overweight, fill = NObeyesdad)
) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  labs(
    title = "Obesity Level Distribution by Family History of Overweight",
    x = "Family History with Overweight",
    y = "Proportion",
    fill = "Obesity Level"
  ) +
  theme_minimal()

#Plot 3: Physical Activity Frequency (FAF) across Obesity Levels
ggplot(
  obesity,
  aes(x = NObeyesdad, y = FAF, fill = NObeyesdad)
) +
  geom_boxplot(alpha = 0.7) +
  coord_flip() +
  labs(
    title = "Physical Activity Frequency by Obesity Level",
    x = "Obesity Level",
    y = "Physical Activity Frequency (0 = None to 3 = High)"
  ) +
  theme_minimal() +
  theme(legend.position = "none")

#Plot 4: Age Distribution across Obesity Levels
ggplot(
  obesity,
  aes(x = NObeyesdad, y = Age, fill = NObeyesdad)
) +
  geom_boxplot(alpha = 0.7) +
  coord_flip() +
  labs(
    title = "Age Distribution by Obesity Level",
    x = "Obesity Level",
    y = "Age (Years)"
  ) +
  theme_minimal() +
  theme(legend.position = "none")


#FEATURE SELECTION & STRATIFIED TRAIN/TEST SPLIT
#Remove Height and Weight to prevent target leakage.
#This is because the target variable NObeyesdad is mathematically derived from BMI (Weight / Height^2).
#Dropping these measurements ensures the models evaluate whether
#lifestyle habits and demographic factors alone can predict obesity levels.
obesity_lifestyle <- obesity %>%
  select(-Height, -Weight)

#Confirm remaining predictors (Should be 14 predictors + 1 target = 15 columns)
dim(obesity_lifestyle)
names(obesity_lifestyle)

#Set seed for reproducibility
set.seed(123)

#Split the data using an 80/20 split (80% training, 20% testing).
#This helps to preserve the exact proportion of all 7 obesity categories
#in both subsets.
train_index <- createDataPartition(
  obesity_lifestyle$NObeyesdad,
  p = 0.80,
  list = FALSE
)
#Create the training dataset (80% of the rows) to build the models
train_data <- obesity_lifestyle[train_index, ]
#Create the test dataset (the remaining 20% of rows) to test the models on unseen data
test_data  <- obesity_lifestyle[-train_index, ]
#Check dimensions of training and testing sets
dim(train_data)
dim(test_data)
#Verify that class proportions remain balanced across train and test splits
prop.table(table(train_data$NObeyesdad))
prop.table(table(test_data$NObeyesdad))



#CROSS-VALIDATION SETUP & MODEL TRAINING
#Set up 10-fold cross-validation on the training set.
#This splits the training data into 10 parts, training on 9 and validating on 1,
#repeating 10 times so that parameters are tuned fairly without touching the test set.
set.seed(123)
ctrl <- trainControl(
  method = "cv",
  number = 10,
  savePredictions = "final"
)

#Model 1: Multinomial/Multiclass Logistic Regression
#Extends logistic regression to the 7 obesity categories in the data.
#Predictors are centered and scaled so all numeric variables share the same scale.
# Model 1: Multinomial/Multiclass Logistic Regression
set.seed(123)
model_multinom <- caret::train(
  NObeyesdad ~ .,
  data = train_data,
  method = "multinom",
  trControl = ctrl,
  preProcess = c("center", "scale"),
  trace = FALSE
)


#Model 2: Decision Tree (CART)
#tuneLength = 10 tests to prevent overfitting.
set.seed(123)
model_tree <- caret::train(
  NObeyesdad ~ .,
  data = train_data,
  method = "rpart",
  trControl = ctrl,
  tuneLength = 10
)

#Model 3: Random Forest (Ensemble Model)
#Tests different numbers of randomly selected predictors at each split.
set.seed(123)
model_rf <- caret::train(
  NObeyesdad ~ .,
  data = train_data,
  method = "rf",
  trControl = ctrl,
  tuneGrid = expand.grid(mtry = c(2, 4, 6, 8)),
  ntree = 300
)

#Model 4: Multi-Layer Deep Neural Network 
#Stacks multiple hidden layers of non-linear activation neurons.
set.seed(123)
model_dnn <- caret::train(
  NObeyesdad ~ .,
  data = train_data,
  method = "mlpML",
  trControl = ctrl,
  preProcess = c("zv", "center", "scale"),
  tuneGrid = expand.grid(
    layer1 = c(16, 32),
    layer2 = c(8, 16),
    layer3 = c(4, 8)
  ),
  maxit = 300
)

# Compare cross-validation accuracy and Kappa across all 4 models
cv_results <- resamples(list(
  Multinomial_LogReg = model_multinom,
  Decision_Tree      = model_tree,
  Random_Forest      = model_rf,
  Deep_Neural_Net    = model_dnn
))

summary(cv_results)

#Extract statistical significance (z-scores and p-values) for Multinomial Logistic Regression
multinom_summary <- summary(model_multinom$finalModel)
z_scores <- multinom_summary$coefficients / multinom_summary$standard.errors
p_values <- (1 - pnorm(abs(z_scores), 0, 1)) * 2

#Round p-values to 4 decimal places to see which predictors are significant (p < 0.05)
round(p_values, 4)

#Also view overall Variable Importance ranked from 0 to 100 across all predictors
varImp(model_multinom)

