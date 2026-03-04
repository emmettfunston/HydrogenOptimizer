H2_KEY_TAGS = [
    "H2_Header_Pressure",
    "H2_Production_Flow",
    "H2_Purity",
    "PSA_Recovery",
    "H2_Compressor_Load",
    "H2_Compressor_Limit_Flag",
    "HC_Makeup_H2_Flow",
    "DHT_Makeup_H2_Flow",
]

H2_OPTIONAL_TAGS = ["H2_Purge_Flow"]

TAG_UNITS = {
    "H": "kmol",
    "P": "kmol/min",
    "C_total": "kmol/min",
    "C_cr": "kmol/min",
    "C_ht": "kmol/min",
    "H_min": "kmol",
    "H_max": "kmol",
    "a_cr": "ratio",
    "a_ht": "ratio",
    "f_hx": "ratio",
    "s_cr": "ratio",
    "s_ht": "ratio",
    "F_cr": "t/min",
    "F_ht": "t/min",
    "S_true": "ppm",
    "S_lab": "ppm",
    "S_spec": "ppm",
    "Pi": "$/min",
    "E": "$/min",
    "pen_H2": "$/min",
    "pen_spec": "$/min",
    "pen_give": "$/min",
    "H2_Header_Pressure": "bar_g",
    "H2_Production_Flow": "kmol/min",
    "H2_Purity": "mol_frac",
    "PSA_Recovery": "ratio",
    "H2_Compressor_Load": "ratio",
    "H2_Compressor_Limit_Flag": "bool",
    "HC_Makeup_H2_Flow": "kmol/min",
    "DHT_Makeup_H2_Flow": "kmol/min",
    "H2_Purge_Flow": "kmol/min",
}

TAG_DESCRIPTIONS = {
    "H2_Header_Pressure": "Derived header pressure from inventory and instantaneous balance.",
    "H2_Production_Flow": "Effective hydrogen production delivered to header.",
    "H2_Purity": "Hydrogen purity estimate drifting with fouling and PSA recovery.",
    "PSA_Recovery": "PSA recovery/efficiency ratio [0..1], slowly drifting.",
    "H2_Compressor_Load": "Normalized compressor load [0..1].",
    "H2_Compressor_Limit_Flag": "True when compressor load is near limit or demand exceeds capacity.",
    "HC_Makeup_H2_Flow": "Hydrocracker makeup hydrogen flow demand.",
    "DHT_Makeup_H2_Flow": "Diesel hydrotreater makeup hydrogen flow demand.",
    "H2_Purge_Flow": "Hydrogen purge/loss flow estimate.",
}

BOOLEAN_TAGS = {"H2_Compressor_Limit_Flag", "H2_scarcity", "offspec", "constraint_hit"}
