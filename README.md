# Soft Computing Assignments
**Student:** Chanikya Nelapatla  
**Reg.No:** 2022503583

## Assignment 1: Fuzzy Membership Functions
**Location:** `fuzzy_membership_functions/`

### Description
Implementation and visualization of four fundamental fuzzy membership functions:
1. **Triangular** - Defined by three points (a, b, c)
2. **Trapezoidal** - Defined by four points (a, b, c, d)
3. **Gaussian** - Bell-shaped curve defined by mean and standard deviation
4. **Sigmoidal** - S-shaped curve defined by slope and center point

### How to Run
```bash
cd fuzzy_membership_functions
pip install -r requirements.txt
python membership_functions.py
```

## Assignment 2: Fuzzy Inference Systems
**Location:** `fuzzy_inference_systems/`

### Description
Implementation and comparison of two fuzzy inference systems:
1. **Mamdani Model**
   - Uses fuzzy sets for inputs and outputs
   - Implements fuzzification, rule evaluation, aggregation, and defuzzification
   - Outputs a fuzzy set that is then defuzzified

2. **TSK (Takagi-Sugeno-Kang) Model**
   - Uses fuzzy sets for inputs but crisp functions for outputs
   - More computationally efficient than Mamdani
   - Output is a weighted average of linear functions

### How to Run
```bash
cd fuzzy_inference_systems
pip install -r requirements.txt
python fuzzy_inference.py
```

### Requirements
- Python 3.7+
- Required packages are listed in each assignment's `requirements.txt`
