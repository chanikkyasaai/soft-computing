"""
Fuzzy Inference Systems: Mamdani vs TSK Model Comparison
Author: Chanikya Sai Nelapatla
Roll Number: 2022503583

This script demonstrates the implementation of two fuzzy inference systems:
1. Mamdani Fuzzy Inference System
2. TSK (Takagi-Sugeno-Kang) Fuzzy Inference System

The problem: Determine appropriate tip amount based on food quality and service quality.
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

# Define the universe of discourse (input and output ranges)
x_qual = np.arange(0, 11, 0.1)  # Food quality: 0-10
x_serv = np.arange(0, 11, 0.1)  # Service quality: 0-10
x_tip  = np.arange(0, 26, 0.1)  # Tip percentage: 0-25%

# ============================================================================
# STEP 1: Define Membership Functions for Inputs and Outputs
# ============================================================================

# Membership functions for Food Quality (input)
qual_lo = fuzz.trimf(x_qual, [0, 0, 5])      # Poor quality
qual_md = fuzz.trimf(x_qual, [0, 5, 10])     # Average quality
qual_hi = fuzz.trimf(x_qual, [5, 10, 10])    # Excellent quality

# Membership functions for Service Quality (input)
serv_lo = fuzz.trimf(x_serv, [0, 0, 5])      # Poor service
serv_md = fuzz.trimf(x_serv, [0, 5, 10])     # Average service
serv_hi = fuzz.trimf(x_serv, [5, 10, 10])    # Excellent service

# Membership functions for Tip (output)
# Used in both Mamdani and TSK models
tip_lo = fuzz.trimf(x_tip, [0, 0, 13])       # Low tip (0-13%)
tip_md = fuzz.trimf(x_tip, [0, 13, 25])      # Medium tip (0-25%)
tip_hi = fuzz.trimf(x_tip, [13, 25, 25])     # High tip (13-25%)

# ============================================================================
# STEP 2: Visualize Membership Functions
# ============================================================================

fig, (ax0, ax1, ax2) = plt.subplots(nrows=3, figsize=(8, 9))

# Plot food quality membership functions
ax0.plot(x_qual, qual_lo, 'b', linewidth=1.5, label='Poor')
ax0.plot(x_qual, qual_md, 'g', linewidth=1.5, label='Average')
ax0.plot(x_qual, qual_hi, 'r', linewidth=1.5, label='Excellent')
ax0.set_title('Food Quality Membership Functions')
ax0.set_xlabel('Food Quality Score')
ax0.set_ylabel('Membership Degree')
ax0.legend()

# Plot service quality membership functions
ax1.plot(x_serv, serv_lo, 'b', linewidth=1.5, label='Poor')
ax1.plot(x_serv, serv_md, 'g', linewidth=1.5, label='Average')
ax1.plot(x_serv, serv_hi, 'r', linewidth=1.5, label='Excellent')
ax1.set_title('Service Quality Membership Functions')
ax1.set_xlabel('Service Quality Score')
ax1.set_ylabel('Membership Degree')
ax1.legend()

# Plot tip membership functions
ax2.plot(x_tip, tip_lo, 'b', linewidth=1.5, label='Low')
ax2.plot(x_tip, tip_md, 'g', linewidth=1.5, label='Medium')
ax2.plot(x_tip, tip_hi, 'r', linewidth=1.5, label='High')
ax2.set_title('Tip Amount Membership Functions')
ax2.set_xlabel('Tip Percentage (%)')
ax2.set_ylabel('Membership Degree')
ax2.legend()

# Clean up the plot appearance
for ax in (ax0, ax1, ax2):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.get_xaxis().tick_bottom()
    ax.get_yaxis().tick_left()

plt.tight_layout()
plt.savefig('membership_functions.png', dpi=300, bbox_inches='tight')
print("✓ Membership functions visualization saved as 'membership_functions.png'")
plt.close()

# ============================================================================
# MAMDANI FUZZY INFERENCE SYSTEM
# ============================================================================
# The Mamdani method uses fuzzy sets for both inputs and outputs.
# It involves: Fuzzification -> Rule Evaluation -> Aggregation -> Defuzzification

print("\n" + "="*70)
print("MAMDANI FUZZY INFERENCE SYSTEM")
print("="*70)
print("Student: Chanikya Sai Nelapatla | Roll No: 2022503583")
print("="*70 + "\n")

# Define input and output linguistic variables
food_quality = ctrl.Antecedent(x_qual, 'food_quality')
service = ctrl.Antecedent(x_serv, 'service')
tip = ctrl.Consequent(x_tip, 'tip')

# Assign membership function names to the variables
names = ['poor', 'average', 'excellent']
food_quality.automf(names=names)
service.automf(names=names)

# Manually define tip membership functions for better control
tip['low'] = fuzz.trimf(tip.universe, [0, 0, 13])
tip['medium'] = fuzz.trimf(tip.universe, [0, 13, 25])
tip['high'] = fuzz.trimf(tip.universe, [13, 25, 25])

# Define fuzzy rules
# Rule 1: If service is poor OR food quality is poor, then tip is low
rule1 = ctrl.Rule(service['poor'] | food_quality['poor'], tip['low'])

# Rule 2: If service is average, then tip is medium
rule2 = ctrl.Rule(service['average'], tip['medium'])

# Rule 3: If service is excellent OR food quality is excellent, then tip is high
rule3 = ctrl.Rule(service['excellent'] | food_quality['excellent'], tip['high'])

# Create control system and simulation
mamdani_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
mamdani = ctrl.ControlSystemSimulation(mamdani_ctrl)

# Test input values
test_food_quality = 6.0
test_service = 8.0

mamdani.input['food_quality'] = test_food_quality
mamdani.input['service'] = test_service

# Compute the fuzzy inference
mamdani.compute()

mamdani_output = mamdani.output['tip']
print(f"Input - Food Quality: {test_food_quality:.1f}/10, Service: {test_service:.1f}/10")
print(f"Output - Recommended Tip (Mamdani): {mamdani_output:.2f}%\n")

# ============================================================================
# TSK (TAKAGI-SUGENO-KANG) FUZZY INFERENCE SYSTEM
# ============================================================================
# The TSK method uses fuzzy sets for inputs but crisp (linear) outputs.
# It's computationally efficient and often preferred in control applications.
# Formula: Output = w1*f1(x) + w2*f2(x) + w3*f3(x) / (w1 + w2 + w3)

print("="*70)
print("TSK (TAKAGI-SUGENO-KANG) FUZZY INFERENCE SYSTEM")
print("="*70)
print("Name: Chanikya Sai Nelapatla | Roll No: 2022503583")
print("="*70 + "\n")

# Define membership functions for TSK (same input fuzzy sets as Mamdani)
tsk_service_lo = fuzz.trimf(x_serv, [0, 0, 5])
tsk_service_md = fuzz.trimf(x_serv, [0, 5, 10])
tsk_service_hi = fuzz.trimf(x_serv, [5, 10, 10])

tsk_food_lo = fuzz.trimf(x_qual, [0, 0, 5])
tsk_food_md = fuzz.trimf(x_qual, [0, 5, 10])
tsk_food_hi = fuzz.trimf(x_qual, [5, 10, 10])

# Use same test input values
tsk_service_input = test_service
tsk_food_input = test_food_quality

# FUZZIFICATION: Calculate membership degrees for each fuzzy set
# Membership degrees for service
service_lo_degree = fuzz.interp_membership(x_serv, tsk_service_lo, tsk_service_input)
service_md_degree = fuzz.interp_membership(x_serv, tsk_service_md, tsk_service_input)
service_hi_degree = fuzz.interp_membership(x_serv, tsk_service_hi, tsk_service_input)

# Membership degrees for food quality
food_lo_degree = fuzz.interp_membership(x_qual, tsk_food_lo, tsk_food_input)
food_md_degree = fuzz.interp_membership(x_qual, tsk_food_md, tsk_food_input)
food_hi_degree = fuzz.interp_membership(x_qual, tsk_food_hi, tsk_food_input)

# RULE EVALUATION AND AGGREGATION
# Rule 1: If (service is poor) OR (food is poor) => tip = 5%
rule1_weight = max(service_lo_degree, food_lo_degree)
rule1_consequent = 5.0

# Rule 2: If (service is average) => tip = 10%
rule2_weight = service_md_degree
rule2_consequent = 10.0

# Rule 3: If (service is excellent) OR (food is excellent) => tip = 20%
rule3_weight = max(service_hi_degree, food_hi_degree)
rule3_consequent = 20.0

# DEFUZZIFICATION: Calculate weighted average output
weighted_sum = (rule1_weight * rule1_consequent + 
                rule2_weight * rule2_consequent + 
                rule3_weight * rule3_consequent)

weight_sum = rule1_weight + rule2_weight + rule3_weight

tsk_output = weighted_sum / weight_sum if weight_sum != 0 else 0

print(f"Input - Food Quality: {tsk_food_input:.1f}/10, Service: {tsk_service_input:.1f}/10")
print(f"Output - Recommended Tip (TSK): {tsk_output:.2f}%\n")

# ============================================================================
# COMPARISON AND ANALYSIS
# ============================================================================

print("="*70)
print("COMPARISON: MAMDANI vs TSK")
print("="*70)
print(f"Input Conditions:")
print(f"  • Food Quality Score: {test_food_quality:.1f}/10")
print(f"  • Service Quality Score: {test_service:.1f}/10")
print()
print(f"Output Results:")
print(f"  • Mamdani FIS Recommendation: {mamdani_output:.2f}%")
print(f"  • TSK FIS Recommendation: {tsk_output:.2f}%")
print()
print("Analysis:")
print(f"  • Difference: {abs(mamdani_output - tsk_output):.2f}%")
print()
print("Key Differences Between Models:")
print("  1. Mamdani uses fuzzy sets for outputs → more linguistic interpretation")
print("  2. TSK uses linear functions for outputs → computationally efficient")
print("  3. Mamdani outputs are defuzzified fuzzy sets")
print("  4. TSK outputs are weighted averages of consequent functions")
print()
print("="*70)
print("Program executed successfully!")
print("Author: Chanikya Sai Nelapatla | Roll No: 2022503583")
print("="*70)
