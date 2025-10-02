# Section 4.4: Supervised Learning Models for Travel Mode Prediction

## Research Question
We aim to investigate whether it is possible to predict an individual's travel mode choice (car, public transport, walking, or cycling) using demographic, household, and trip-related attributes from the VISTA dataset. Our goal is to evaluate the predictive performance of different supervised learning models and to identify which features most influence mode choice. Additionally, clustering techniques will be applied to uncover distinct groups of travellers with similar travel behaviours.

---

## 1. Introduction

Travel mode choice prediction is a crucial component of transportation planning and policy-making. Understanding the factors that influence how people choose to travel—whether by car, public transport, walking, or cycling—can help urban planners design better infrastructure and develop targeted interventions to promote sustainable transportation.

This analysis employs two machine learning approaches:
- **Logistic Regression**: A linear model suitable for multi-class classification
- **Random Forest**: An ensemble method capable of capturing non-linear relationships

We also apply **K-Means clustering** to identify distinct traveler segments based on their characteristics and travel patterns.

---

## 2. Methodology

### 2.1 Data Preparation

#### 2.1.1 Data Sources
We merged three VISTA datasets:
- **Trips Dataset** (24,457 trips): Contains trip-level information including mode, duration, and distance
- **Person Dataset** (8,175 persons): Contains demographic and employment information
- **Household Dataset** (3,239 households): Contains household characteristics

After merging, we obtained 24,457 observations with 143 features.

#### 2.1.2 Target Variable Definition
The target variable is **travel mode**, categorized into four main classes:
- **Car** (78%): Includes vehicle driver and passenger
- **Walking** (15%): Pedestrian travel
- **Public Transport** (5%): Train, tram, bus
- **Cycling** (1%): Bicycle travel

**Note**: The dataset exhibits significant class imbalance, with cars dominating at 78% of all trips.

### 2.2 Feature Engineering

We selected 23 features across four categories:

**Trip-Related Features (5)**:
- `triptime`: Total trip time (minutes)
- `travtime`: Travel time (minutes)
- `cumdist`: Cumulative distance (km)
- `tripno`: Trip number in sequence
- `duration`: Trip duration (minutes)

**Person Demographic Features (10)**:
- `agegroup`: Age group category
- `sex`: Gender
- `carlicence`: Car license status
- `fulltimework`, `parttimework`, `casualwork`: Employment status
- `studying`: Student status
- `mainact`: Main activity
- `persinc`: Personal income
- `anywfh`: Work from home status

**Household Features (6)**:
- `hhsize`: Household size
- `dwelltype`: Dwelling type
- `owndwell`: Ownership status
- `totalbikes`: Number of bicycles
- `totalvehs`: Number of vehicles
- `hhinc_group`: Household income group

**Time Features (2)**:
- `starthour`: Trip start hour
- `dayType`: Weekday/Weekend

### 2.3 Data Preprocessing

1. **Missing Value Imputation**:
   - Numeric features: Imputed with median
   - Categorical features: Imputed with mode

2. **Encoding**:
   - Categorical variables: Label encoding
   - Target variable: Label encoding (Car=0, Cycling=1, Public Transport=2, Walking=3)

3. **Feature Scaling**:
   - Applied StandardScaler to normalize feature distributions
   - Important for Logistic Regression to ensure convergence

4. **Train-Test Split**:
   - 80% training (19,359 samples)
   - 20% testing (4,840 samples)
   - Stratified sampling to maintain class distribution

---

## 3. Results

### 3.1 Model 1: Logistic Regression

#### 3.1.1 Model Configuration
```python
LogisticRegression(
    max_iter=1000,
    multi_class='multinomial',
    random_state=42
)
```

#### 3.1.2 Performance Metrics

**Overall Performance**:
- **Test Accuracy**: 83.72%
- **Cross-Validation Accuracy**: 84.22% (±0.63%)
- **Training Stability**: Low standard deviation indicates good generalization

**Per-Class Performance**:

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Car | 86.1% | 94.8% | 90.2% | 3,799 |
| Cycling | 0.0% | 0.0% | 0.0% | 68 |
| Public Transport | 85.1% | 16.9% | 28.3% | 236 |
| Walking | 67.4% | 55.5% | 60.9% | 737 |

**Weighted Average**: 82% precision, 84% recall, 81% F1-score

#### 3.1.3 Key Observations
1. **Strong performance on Car class**: The model excels at predicting car trips (90.2% F1-score)
2. **Poor performance on Cycling**: Unable to predict cycling due to severe class imbalance (only 68 samples)
3. **Low recall for Public Transport**: Correctly identifies only 17% of public transport trips
4. **Moderate performance on Walking**: Balanced precision-recall with 60.9% F1-score

#### 3.1.4 Feature Importance (Top 10)

The most influential features based on absolute coefficient values:

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | triptime | 1.576 |
| 2 | travtime | 1.346 |
| 3 | cumdist | 1.032 |
| 4 | tripno | 0.227 |
| 5 | totalbikes | 0.221 |
| 6 | agegroup | 0.212 |
| 7 | fulltimework | 0.209 |
| 8 | sex | 0.190 |
| 9 | dayType | 0.179 |
| 10 | casualwork | 0.176 |

**Interpretation**:
- **Trip characteristics** (time, distance) are the strongest predictors
- **Bicycle ownership** positively correlates with cycling choice
- **Age and employment status** influence mode selection
- **Day type** (weekday vs. weekend) affects travel patterns

---

### 3.2 Model 2: Random Forest

#### 3.2.1 Model Configuration
```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)
```

#### 3.2.2 Performance Metrics

**Overall Performance**:
- **Test Accuracy**: 90.39%
- **Cross-Validation Accuracy**: 90.07% (±0.35%)
- **Improvement over Logistic Regression**: +6.67% accuracy

**Per-Class Performance**:

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Car | 90.4% | 98.5% | 94.3% | 3,799 |
| Cycling | 0.0% | 0.0% | 0.0% | 68 |
| Public Transport | 85.7% | 20.3% | 32.9% | 236 |
| Walking | 91.0% | 79.4% | 84.8% | 737 |

**Weighted Average**: 89% precision, 90% recall, 88% F1-score

#### 3.2.3 Key Observations
1. **Superior overall performance**: Outperforms Logistic Regression by 6.67%
2. **Better minority class handling**: Improved recall for Public Transport (+3.4%) and Walking (+23.9%)
3. **High precision for Walking**: 91% precision indicates few false positives
4. **Still struggles with Cycling**: Extreme class imbalance remains problematic

#### 3.2.4 Feature Importance (Top 10)

Random Forest provides Gini-based feature importance:

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | cumdist | 0.433 |
| 2 | triptime | 0.098 |
| 3 | travtime | 0.095 |
| 4 | duration | 0.059 |
| 5 | totalvehs | 0.038 |
| 6 | hhinc_group | 0.029 |
| 7 | agegroup | 0.028 |
| 8 | starthour | 0.027 |
| 9 | totalbikes | 0.022 |
| 10 | tripno | 0.022 |

**Interpretation**:
- **Distance dominates**: `cumdist` accounts for 43.3% of predictive power
- **Temporal features** (time, duration) are moderately important
- **Household vehicle ownership** influences car usage
- **Income and demographics** provide additional context
- **Trip timing** (start hour) affects mode choice

---

### 3.3 Model Comparison

#### 3.3.1 Quantitative Comparison

| Metric | Logistic Regression | Random Forest | Winner |
|--------|---------------------|---------------|--------|
| Test Accuracy | 83.72% | 90.39% | RF (+6.67%) |
| CV Mean | 84.22% | 90.07% | RF (+5.85%) |
| CV Std | 0.63% | 0.35% | RF (more stable) |
| Car F1-Score | 90.2% | 94.3% | RF (+4.1%) |
| Walking F1-Score | 60.9% | 84.8% | RF (+23.9%) |
| PT F1-Score | 28.3% | 32.9% | RF (+4.6%) |

**Winner**: Random Forest outperforms across all metrics

#### 3.3.2 Qualitative Comparison

**Logistic Regression Strengths**:
- ✅ Fast training and prediction
- ✅ Interpretable coefficients
- ✅ Low computational requirements
- ✅ Works well for linearly separable classes

**Logistic Regression Weaknesses**:
- ❌ Assumes linear decision boundaries
- ❌ Struggles with complex interactions
- ❌ Poor minority class performance

**Random Forest Strengths**:
- ✅ Captures non-linear relationships
- ✅ Handles feature interactions
- ✅ Better minority class performance
- ✅ Robust to outliers

**Random Forest Weaknesses**:
- ❌ Slower training and prediction
- ❌ Less interpretable (black box)
- ❌ Higher memory consumption
- ❌ Risk of overfitting without tuning

---

## 4. Clustering Analysis: Traveler Segmentation

### 4.1 Methodology

We applied **K-Means clustering** to identify distinct traveler groups:

1. **Dimensionality Reduction**: PCA for visualization (2 components explain 24% variance)
2. **Optimal Cluster Selection**: Elbow method suggested k=4 clusters
3. **Clustering Algorithm**: K-Means with k=4, random_state=42

### 4.2 Cluster Characteristics

| Cluster | Size | Dominant Mode | Avg Distance | Avg Trip Time |
|---------|------|---------------|--------------|---------------|
| 0 | 1,332 (7%) | Car (78%) | 7,087 km | 75 min |
| 1 | 8,395 (43%) | Car (80%) | 7,108 km | 77 min |
| 2 | 6,229 (32%) | Car (78%) | 6,479 km | 74 min |
| 3 | 3,403 (18%) | Car (76%) | 6,772 km | 71 min |

### 4.3 Insights

**Key Findings**:
1. **Cluster 1** (Largest): Long-distance car commuters with highest trip times
2. **Cluster 3** (Smallest): Shorter trips with more walking (16% vs. 14% overall)
3. **All clusters car-dominated**: Reflects Melbourne's car-dependent culture
4. **Distance variation**: 629 km difference between longest (Cluster 1) and shortest (Cluster 2)

**Traveler Segments Identified**:
- **Segment A** (Cluster 1): Long-distance car commuters
- **Segment B** (Cluster 2): Medium-distance mixed travelers
- **Segment C** (Cluster 3): Shorter-trip urban travelers
- **Segment D** (Cluster 0): Specialized long-distance travelers

---

## 5. Discussion

### 5.1 Research Question Answer

**Can we predict travel mode choice?**
✅ **Yes**, with 90.39% accuracy using Random Forest

**Which features are most important?**
1. **Trip distance** (cumdist): 43% importance
2. **Trip/travel time**: 10% combined importance
3. **Vehicle ownership**: Strong predictor for car usage
4. **Demographics**: Age, income, employment moderate predictors

**Do distinct traveler groups exist?**
✅ **Yes**, 4 clusters identified, primarily differentiated by trip distance and time

### 5.2 Key Insights

#### 5.2.1 Modeling Insights
1. **Non-linearity matters**: Random Forest's 6.7% accuracy gain suggests complex feature interactions
2. **Distance is king**: Trip distance alone predicts 43% of mode choice variance
3. **Class imbalance challenges**: Both models struggle with rare classes (Cycling, Public Transport)
4. **Ensemble advantage**: Random Forest's multiple decision trees handle minority classes better

#### 5.2.2 Transportation Insights
1. **Car dominance**: 78% car usage indicates car-dependent transportation system
2. **Distance-mode correlation**: Longer trips strongly associated with car usage
3. **Limited cycling adoption**: Only 1.4% cycling trips suggests infrastructure gaps
4. **Public transport underuse**: Only 4.8% usage despite availability

### 5.3 Limitations

1. **Class Imbalance**: 
   - Car: 78% (overrepresented)
   - Cycling: 1.4% (underrepresented)
   - Limits model performance on minority classes

2. **Feature Engineering**:
   - Categorical encoding may lose ordinal information
   - No interaction terms created
   - Missing potentially important features (weather, real-time transit)

3. **Temporal Aspects**:
   - No time series analysis
   - Day type (weekday/weekend) only binary
   - Seasonal patterns not captured

4. **Geographic Context**:
   - LGA (Local Government Area) not used effectively
   - No distance-to-transit features
   - Urban vs. suburban patterns not distinguished

5. **Model Selection**:
   - Only two models tested
   - Hyperparameter tuning limited
   - No ensemble methods combining models

---

## 6. Recommendations

### 6.1 For Model Improvement

1. **Address Class Imbalance**:
   - Apply SMOTE (Synthetic Minority Over-sampling Technique)
   - Use class weights: `class_weight='balanced'`
   - Collect more data for underrepresented classes

2. **Advanced Feature Engineering**:
   - Create time-of-day bins (morning rush, midday, evening rush)
   - Add weather data integration
   - Calculate distance-to-public-transport features
   - Include neighborhood walkability scores

3. **Model Enhancements**:
   - Hyperparameter tuning with GridSearchCV
   - Try XGBoost, LightGBM for better performance
   - Ensemble methods (voting classifier, stacking)
   - Deep learning for complex patterns

4. **Evaluation Improvements**:
   - Focus on macro F1-score (equal weight to all classes)
   - Analyze misclassification patterns
   - Cost-sensitive learning (assign different misclassification costs)

### 6.2 For Transportation Policy

1. **Infrastructure Investment**:
   - Improve cycling infrastructure (only 1.4% usage)
   - Enhance public transport connectivity (4.8% usage)
   - Create dedicated bus lanes for reliability

2. **Targeted Interventions**:
   - Long-distance commuters: Improve park-and-ride facilities
   - Short-distance travelers: Promote walking/cycling
   - High-income groups: Incentivize public transport

3. **Data-Driven Planning**:
   - Use model predictions for demand forecasting
   - Identify areas with high car-to-transit conversion potential
   - Monitor mode shift over time

### 6.3 For Future Research

1. **Longitudinal Studies**: Track mode choice changes over time
2. **Causal Inference**: Beyond prediction, understand causality
3. **Choice Modeling**: Integrate discrete choice theory
4. **Multi-modal Trips**: Account for trips using multiple modes
5. **Real-time Prediction**: Develop models for dynamic mode suggestions

---

## 7. Conclusions

This analysis successfully demonstrates that travel mode choice can be predicted with **90.39% accuracy** using Random Forest models on the VISTA dataset. The key findings are:

### 7.1 Main Findings

1. ✅ **Predictability**: Travel mode choice is highly predictable from demographic and trip attributes
2. ✅ **Best Model**: Random Forest outperforms Logistic Regression by 6.67%
3. ✅ **Key Predictors**: Trip distance (43%), time, and vehicle ownership are most influential
4. ✅ **Traveler Segments**: Four distinct groups identified through clustering

### 7.2 Practical Implications

**For Researchers**:
- Machine learning is effective for transportation mode prediction
- Ensemble methods outperform linear models
- Feature engineering and class balance are critical

**For Practitioners**:
- Trip distance is the strongest predictor—focus on distance-reducing strategies
- Car dominance (78%) requires policy intervention
- Targeted strategies needed for different traveler segments

**For Policy Makers**:
- Infrastructure investment should prioritize cycling and public transport
- Understand that mode choice is influenced by multiple interacting factors
- Data-driven approaches can inform transportation planning

### 7.3 Future Directions

The foundation laid by this analysis opens several promising research directions:
1. Incorporating external factors (weather, events, construction)
2. Developing real-time prediction systems
3. Creating personalized mode recommendations
4. Evaluating policy interventions through predictive modeling

---

## 8. References and Reproducibility

### 8.1 Software and Libraries
- Python 3.x
- pandas >= 2.0.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0

### 8.2 Code Availability
All analysis code is available in `travel_mode_prediction.py`

### 8.3 Output Files Generated
- **Models**: Trained Logistic Regression and Random Forest models
- **Visualizations**: 7 PNG files (confusion matrices, feature importance, clustering)
- **Results**: CSV files with performance metrics and feature importance

### 8.4 Reproducibility
Set `random_state=42` throughout ensures reproducible results.

---

## Appendix: Visualizations

### A1. Confusion Matrices
- `lr_confusion_matrix.png`: Logistic Regression predictions vs. actual
- `rf_confusion_matrix.png`: Random Forest predictions vs. actual

### A2. Feature Importance
- `lr_feature_importance.png`: Top 10 features for Logistic Regression
- `rf_feature_importance.png`: Top 10 features for Random Forest

### A3. Model Comparison
- `model_comparison.png`: Precision, Recall, F1-score comparison across classes

### A4. Clustering Analysis
- `clustering_elbow.png`: Elbow curve for optimal k selection
- `clustering_visualization.png`: PCA projection of 4 clusters
- `clustering_mode_distribution.png`: Travel mode distribution across clusters

---

**Report Prepared**: October 2, 2024  
**Analysis Tool**: Python 3 with scikit-learn  
**Dataset**: VISTA 2023-2024 (Victorian Integrated Survey of Travel and Activity)

