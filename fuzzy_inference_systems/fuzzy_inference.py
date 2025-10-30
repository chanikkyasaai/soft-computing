import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

# Generate universe variables
#   * Service and Food Quality have a range of 0 to 10
#   * Tip has a range of 0 to 25%
x_qual = np.arange(0, 11, 0.1)
x_serv = np.arange(0, 11, 0.1)
x_tip  = np.arange(0, 26, 0.1)

# Generate fuzzy membership functions
# Service quality
qual_lo = fuzz.trimf(x_qual, [0, 0, 5])
qual_md = fuzz.trimf(x_qual, [0, 5, 10])
qual_hi = fuzz.trimf(x_qual, [5, 10, 10])

# Food quality
serv_lo = fuzz.trimf(x_serv, [0, 0, 5])
serv_md = fuzz.trimf(x_serv, [0, 5, 10])
serv_hi = fuzz.trimf(x_serv, [5, 10, 10])

# Tip
# For Mamdani model
tip_lo = fuzz.trimf(x_tip, [0, 0, 13])
tip_md = fuzz.trimf(x_tip, [0, 13, 25])
tip_hi = fuzz.trimf(x_tip, [13, 25, 25])

# Visualize these universes and membership functions
fig, (ax0, ax1, ax2) = plt.subplots(nrows=3, figsize=(8, 9))

ax0.plot(x_qual, qual_lo, 'b', linewidth=1.5, label='Poor')
ax0.plot(x_qual, qual_md, 'g', linewidth=1.5, label='Average')
ax0.plot(x_qual, qual_hi, 'r', linewidth=1.5, label='Excellent')
ax0.set_title('Food Quality')
ax0.legend()

ax1.plot(x_serv, serv_lo, 'b', linewidth=1.5, label='Poor')
ax1.plot(x_serv, serv_md, 'g', linewidth=1.5, label='Average')
ax1.plot(x_serv, serv_hi, 'r', linewidth=1.5, label='Excellent')
ax1.set_title('Service Quality')
ax1.legend()

ax2.plot(x_tip, tip_lo, 'b', linewidth=1.5, label='Low')
ax2.plot(x_tip, tip_md, 'g', linewidth=1.5, label='Medium')
ax2.plot(x_tip, tip_hi, 'r', linewidth=1.5, label='High')
ax2.set_title('Tip Amount')
ax2.legend()

# Turn off top/right axes
for ax in (ax0, ax1, ax2):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.get_xaxis().tick_bottom()
    ax.get_yaxis().tick_left()

plt.tight_layout()
plt.savefig('membership_functions.png', dpi=300, bbox_inches='tight')

# ====================================
# Mamdani Fuzzy Inference System
# ====================================
print("\n=== Mamdani Fuzzy Inference System ===")

# Input variables
food_quality = ctrl.Antecedent(x_qual, 'food_quality')
service = ctrl.Antecedent(x_serv, 'service')

# Output variable
tip = ctrl.Consequent(x_tip, 'tip')

# Membership functions for Mamdani
names = ['poor', 'average', 'excellent']
food_quality.automf(names=names)
service.automf(names=names)

tip['low'] = fuzz.trimf(tip.universe, [0, 0, 13])
tip['medium'] = fuzz.trimf(tip.universe, [0, 13, 25])
tip['high'] = fuzz.trimf(tip.universe, [13, 25, 25])

# Rules
rule1 = ctrl.Rule(service['poor'] | food_quality['poor'], tip['low'])
rule2 = ctrl.Rule(service['average'], tip['medium'])
rule3 = ctrl.Rule(service['excellent'] | food_quality['excellent'], tip['high'])

# Control System
mamdani_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
mamdani = ctrl.ControlSystemSimulation(mamdani_ctrl)

# Pass inputs to the ControlSystem using the 'input' dictionary
mamdani.input['food_quality'] = 6.0
mamdani.input['service'] = 8.0

# Crunch the numbers
mamdani.compute()

print(f"Mamdani Tip: {mamdani.output['tip']:.2f}%")

# ====================================
# TSK Fuzzy Inference System
# ====================================
print("\n=== TSK Fuzzy Inference System ===")

# TSK uses the same input variables
# But different rule consequents (linear functions)

# TSK Rules
# Rule 1: If service is poor or food is poor, then tip = 5%
# Rule 2: If service is average, then tip = 10%
# Rule 3: If service is excellent or food is excellent, then tip = 20%

# For TSK, we'll implement it manually
# Membership functions for TSK (same as before)
service_lo = fuzz.trimf(x_serv, [0, 0, 5])
service_md = fuzz.trimf(x_serv, [0, 5, 10])
service_hi = fuzz.trimf(x_serv, [5, 10, 10])

food_lo = fuzz.trimf(x_qual, [0, 0, 5])
food_md = fuzz.trimf(x_qual, [0, 5, 10])
food_hi = fuzz.trimf(x_qual, [5, 10, 10])

# Input values
service_val = 8.0
food_val = 6.0

# Calculate membership values for service
service_lo_val = fuzz.interp_membership(x_serv, service_lo, service_val)
service_md_val = fuzz.interp_membership(x_serv, service_md, service_val)
service_hi_val = fuzz.interp_membership(x_serv, service_hi, service_val)

# Calculate membership values for food
food_lo_val = fuzz.interp_membership(x_qual, food_lo, food_val)
food_md_val = fuzz.interp_membership(x_qual, food_md, food_val)
food_hi_val = fuzz.interp_membership(x_qual, food_hi, food_val)

# TSK Rules
# Rule 1: If service is poor or food is poor, then tip = 5%
rule1_activation = max(service_lo_val, food_lo_val)
rule1_output = 5.0  # 5%

# Rule 2: If service is average, then tip = 10%
rule2_activation = service_md_val
rule2_output = 10.0  # 10%

# Rule 3: If service is excellent or food is excellent, then tip = 20%
rule3_activation = max(service_hi_val, food_hi_val)
rule3_output = 20.0  # 20%

# Calculate weighted average
numerator = (rule1_activation * rule1_output + 
             rule2_activation * rule2_output + 
             rule3_activation * rule3_output)

denominator = (rule1_activation + rule2_activation + rule3_activation)

tsk_tip = numerator / denominator if denominator != 0 else 0

print(f"TSK Tip: {tsk_tip:.2f}%")

# Comparison
print("\n=== Comparison ===")
print(f"For Service = 8.0 and Food Quality = 6.0:")
print(f"- Mamdani Tip: {mamdani.output['tip']:.2f}%")
print(f"- TSK Tip: {tsk_tip:.2f}%")
print("\nThe TSK model provides a more straightforward, rule-based approach with linear outputs,")
print("while the Mamdani model offers more nuanced outputs through defuzzification.")
