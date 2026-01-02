# Central settings for the project

# Medical thresholds used in feature engineering
MEDICAL_THRESHOLDS = {
    'glucose': 140,         # mg/dL, common threshold for high glucose
    'bmi': 30,              # kg/m^2, obesity threshold
    'blood_pressure': 80    # mmHg, an example threshold for elevated BP
}

# Plotting defaults
PLOT_STYLE = 'seaborn'
COLOR_PALETTE = 'pastel'
FIGURE_SIZE = (10, 6)
