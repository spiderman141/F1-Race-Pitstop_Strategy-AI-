# F1 Race Strategy Analysis & Pit-Stop Decision Support System

## 1. Project Title
**F1 Race Strategy Analysis & Pit-Stop Decision Support System**

---

## 2. Project Overview
Formula 1 (F1) races are decided not only by car speed and driver skill, but also by race strategy—especially when to pit and which tyre compound to use. Making the right pit-stop decision requires analyzing lap times, tyre wear, fuel load changes, track conditions, and pit-lane time loss.

This project plans to build a data-driven **F1 Race Strategy Analysis & Pit-Stop Decision Support System** using Python, historical F1 race data from Kaggle CSV datasets, machine learning, and an interactive web dashboard. The system will load and join historical timing, pit-stop, and race metadata tables, analyze stint and lap-time progression, predict future lap times using available race features, and simulate alternative pit-stop strategies to help compare race outcomes.

---

## 3. Problem Statement
During a Formula 1 race, teams must decide the best lap to pit and the best tyre compound sequence (such as Soft, Medium, or Hard) while balancing tyre grip against tyre degradation and pit-stop time loss. 

For students, analysts, and motorsport enthusiasts, raw timing data alone is difficult to interpret without specialized tools. Manually comparing tyre stints, weather effects, and pit-window trade-offs across dozens of laps is time-consuming and error-prone. There is a need for an accessible, structured system that processes historical F1 race data, models lap-time behavior using machine learning, and simulates pit-stop strategies in a clear visual interface.

---

## 4. Project Objectives
The main objectives of the planned system are:
- To load, join, and preprocess historical Formula 1 race, lap, pit-stop, and result data from downloaded Kaggle CSV datasets.
- To analyze stint-level lap-time progression and degradation patterns (and tyre compound effects if a supplementary tyre-strategy dataset is added later).
- To train and evaluate machine learning regression models that predict lap times based on historical race, driver, circuit, and stint features.
- To build a pit-stop strategy simulator that compares 1-stop, 2-stop, and alternative pit-window strategies.
- To support race-condition and circuit-level performance comparisons using available historical attributes (without fabricating missing weather or tyre telemetry).
- To present all analyses, predictions, and simulations through an easy-to-use Streamlit dashboard.

---

## 5. Main Features and Modules

### 5.1 F1 Race Data Explorer
- Allows users to select a race season, Grand Prix event, circuit, and driver.
- Displays driver lap times, qualifying/grid positions, race results, finishing status, and pit-stop laps from the joined CSV tables.
- Filters out anomalous laps (such as pit-stop laps or extreme slow laps) for cleaner analysis.

### 5.2 Tyre Degradation Analysis
- Tracks how lap times change as stint length (laps completed since the start of the race or last pit stop) increases.
- Estimates degradation trends across stints using `lap_times.csv` and `pit_stops.csv`.
- If a supplementary tyre-strategy dataset is added later, enables compound-specific degradation comparisons (Soft, Medium, Hard) without fabricating missing compound labels.

### 5.3 Machine Learning Lap-Time Prediction
- Uses historical race features (such as lap number, stint lap, circuit, driver, constructor, and grid/race context) to predict expected lap times.
- Supports comparing different regression models to select the most accurate predictor.
- Saves trained models for reuse in the strategy simulator without retraining every time.

### 5.4 Pit-Stop Strategy Simulator
- Simulates total race time for different pit-stop plans (for example, 1-stop vs. 2-stop strategies) and pit-lap windows.
- Accounts for historical pit-stop duration/time loss from `pit_stops.csv` and predicted lap times across each stint.
- Helps users compare which strategy yields the lowest overall race time under given assumptions.

### 5.5 Race Conditions Analysis
- Analyzes how circuit characteristics, altitude/location, era/year, and race-specific factors influence lap times and pit-stop patterns.
- Weather-specific analysis (air/track temperature, rainfall) is only included if a supplementary weather dataset is added later; missing weather values will not be fabricated.

### 5.6 Streamlit Dashboard
- Provides a clean, interactive web interface combining all modules.
- Includes sidebar filters for selecting races, drivers, and simulation parameters.
- Displays interactive charts, comparison tables, and strategy recommendations in one place.

---

## 6. Technology Stack
- **Python**: Core programming language for data processing, modeling, simulation, and dashboard development.
- **Pandas and NumPy**: Used for loading and joining Kaggle CSV files, data cleaning, feature engineering, and numerical computations.
- **Scikit-learn**: Used to build, train, and evaluate machine learning regression models for lap-time prediction.
- **Matplotlib and Plotly**: Used to generate static and interactive visualizations such as lap-time trends, stint degradation curves, and strategy comparisons.
- **Streamlit**: Used to build the interactive web-based user interface and dashboard.
- **Joblib**: Used to save and load trained machine learning models efficiently.

---

## 7. Dataset Requirements and Planned Data Fields
Instead of live API downloads, the system will use offline **Kaggle CSV datasets** stored locally in `data/raw/`.

### Primary Dataset
- **Source**: *Formula 1 World Championship (1950–2024)* by Rohan Rao on Kaggle.
- **Storage Location**: `data/raw/`
- **Core CSV Files**:
  - `races.csv`: Race metadata (year, round, Grand Prix name, date, `circuitId`).
  - `circuits.csv`: Circuit details (name, location, country, latitude, longitude, altitude).
  - `drivers.csv`: Driver details (`driverId`, driver code, forename, surname, nationality).
  - `constructors.csv`: Team/constructor details (`constructorId`, name, nationality).
  - `lap_times.csv`: Lap-by-lap timing records (`raceId`, `driverId`, lap, position, time, milliseconds).
  - `pit_stops.csv`: Pit-stop records (`raceId`, `driverId`, stop number, lap, time, duration, milliseconds).
  - `results.csv`: Final race results (`raceId`, `driverId`, `constructorId`, grid, position, points, laps, `statusId`).
  - `qualifying.csv`: Qualifying session results (`raceId`, `driverId`, `constructorId`, q1, q2, q3, position).
  - `status.csv`: Lookup table mapping `statusId` to finishing/retirement status descriptions.
- **Supplementary Dataset (Optional)**: A supplementary tyre-strategy dataset may be added later to provide tyre compound information if needed. Missing tyre or weather fields will not be fabricated.

### Connecting Historical CSV Tables (Relational Joins)
The CSV tables are structured relationally and will be joined in Pandas using their shared keys:
- **`raceId`**: Links `races.csv` with `lap_times.csv`, `pit_stops.csv`, `results.csv`, and `qualifying.csv` so every lap, pit stop, and result is tied to a specific Grand Prix and season.
- **`driverId`**: Links `drivers.csv` with `lap_times.csv`, `pit_stops.csv`, `results.csv`, and `qualifying.csv` to attach driver names/codes to lap-by-lap timing and pit-stop events.
- **`constructorId`**: Links `constructors.csv` with `results.csv` and `qualifying.csv` to associate each driver's race entry with their team.
- **`circuitId`**: Links `circuits.csv` with `races.csv` to attach track name, location, and altitude to each race.
- **`statusId`**: Links `status.csv` with `results.csv` to identify whether a driver finished the race or retired (e.g., mechanical failure or collision).

### Planned Data Fields
- **Race & Circuit Info**: `raceId`, year, round, Grand Prix name, `circuitId`, circuit name, country, altitude.
- **Driver & Team Info**: `driverId`, driver name/code, `constructorId`, constructor name, grid position, qualifying times, finishing `statusId`.
- **Lap & Pit-Stop Data**: Lap number, lap time in milliseconds/seconds, race position, pit-stop number, pit-stop lap, pit-stop duration in milliseconds/seconds.
- **Derived Features (Planned)**: Stint number (incremented after each pit stop in `pit_stops.csv`), stint lap / estimated tyre age (laps since race start or last pit stop), fuel-load proxy (remaining laps in the race), and clean-lap flag.

---

## 8. Machine Learning Approach and Evaluation Metrics

### Machine Learning Approach
1. **Problem Type**: Supervised Regression (predicting continuous lap time in seconds).
2. **Data Preprocessing**:
   - Remove invalid or outlier laps (e.g., pit-stop in/out laps, lap 1 standing start, or extreme slow laps caused by race disruptions).
   - Handle missing values and encode categorical features such as driver, constructor, or circuit.
   - Split data into training and testing sets to evaluate generalization on unseen laps.
3. **Planned Models**:
   - Baseline model (e.g., Linear Regression) for simple comparison.
   - Tree-based ensemble models (e.g., Random Forest Regressor, Gradient Boosting Regressor) to capture non-linear tyre degradation and track effects.

### Evaluation Metrics
The trained models will be evaluated on the test dataset using standard regression metrics:
- **MAE (Mean Absolute Error)**: Measures the average prediction error in seconds, making it easy to interpret in racing terms.
- **RMSE (Root Mean Squared Error)**: Penalizes larger prediction errors more heavily to check model stability.
- **R² Score (Coefficient of Determination)**: Measures how well the model explains the variance in lap times.

---

## 9. System Architecture and Workflow

### Planned System Workflow
1. **Data Acquisition Layer**: Load the downloaded Kaggle CSV files (`races.csv`, `drivers.csv`, `constructors.csv`, `circuits.csv`, `lap_times.csv`, `pit_stops.csv`, `results.csv`, `qualifying.csv`, `status.csv`) from `data/raw/`.
2. **Data Preprocessing & Feature Engineering Layer**: Join tables on `raceId`, `driverId`, `constructorId`, `circuitId`, and `statusId` using Pandas/NumPy, filter out anomalous laps, and derive stint-level and fuel-proxy features.
3. **Analytics & Modeling Layer**:
   - Perform exploratory lap-time, stint-progression, and pit-stop analysis.
   - Train Scikit-learn regression models and persist the best-performing model using Joblib.
4. **Simulation Engine Layer**: Use the saved ML model and historical/configurable pit-stop duration parameters to simulate total race times for different pit-stop strategies.
5. **Presentation Layer (Streamlit)**: Display interactive charts, race explorer views, model predictions, and strategy comparisons to the user.

### Architecture Diagram
```text
+-----------------------------------+
|  Kaggle CSV Datasets (data/raw/)  |
+-----------------------------------+
                  |
                  v
+-----------------------------------+
|  Table Joins, Cleaning & Feature  |
|   Engineering (Pandas & NumPy)    |
+-----------------------------------+
          |               |
          v               v
+------------------+  +------------------------+
| Exploratory &    |  | ML Lap-Time Model      |
| Stint Analysis   |  | (Scikit-learn, Joblib) |
+------------------+  +------------------------+
          |               |
          +-------+-------+
                  |
                  v
+-----------------------------------+
|   Pit-Stop Strategy Simulator     |
+-----------------------------------+
                  |
                  v
+-----------------------------------+
|   Interactive Streamlit Dashboard |
|      (Matplotlib & Plotly)        |
+-----------------------------------+
```

---

## 10. Expected Project Output
Upon completion, the project is expected to deliver:
- A clean, modular Python codebase for fetching and preprocessing F1 race data.
- Trained and serialized machine learning models capable of predicting lap times from race and tyre features.
- A functional pit-stop strategy simulator that compares alternative pit windows and tyre compound choices.
- An interactive Streamlit web dashboard featuring race data exploration, tyre degradation plots, weather impact charts, and strategy simulation results.
- Project documentation explaining setup, usage, and system design for academic evaluation.

---

## 11. Project Limitations
- **Missing Tyre & Weather Telemetry in Primary Dataset**: The primary Kaggle dataset (*Formula 1 World Championship 1950–2024*) does not include tyre compound labels or track/air weather data. Unless a supplementary tyre-strategy dataset is added, tyre-specific modeling relies on stint-length proxies rather than exact compounds, and weather effects are not modeled.
- **Unpredictable Race Events**: The simulator cannot accurately predict random events such as crashes, mechanical failures, red flags, or sudden Safety Car deployments.
- **Traffic and Overtaking**: Real-world lap times are affected by dirty air, traffic, and battles with other cars, which are difficult to model purely from timing data.
- **Unobserved Team Data**: Official F1 teams use private telemetry (such as exact fuel load, brake temperatures, and tyre surface/core temperatures) that is not available in public CSV datasets.
- **Track-Specific Generalization**: A model trained on one circuit or era may not generalize well to another circuit or regulation era without retraining or filtering.
- **Historical Data Dependency**: The system is designed for post-race analysis and simulation using historical CSV data rather than real-time live race-wall telemetry.
