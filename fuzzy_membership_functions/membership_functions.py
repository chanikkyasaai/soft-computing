"""
Fuzzy Membership Functions - Implementation and Visualization
Assignment 2: Soft Computing
Name: Chanikya Sai Nelapatla
Roll Number: 2022503583

This module implements and visualizes at least 10 commonly used fuzzy membership functions.
Each function maps input values to membership degrees between 0 and 1.
"""

import numpy as np
import matplotlib.pyplot as plt

# ============================================================================
# FUZZY MEMBERSHIP FUNCTIONS - COLLECTION OF 10+ FUNCTIONS
# ============================================================================

def triangular_mf(x, a, b, c):
    """
    Triangular Membership Function
    Parameters: a (left), b (peak), c (right)
    Linear rise from 0 to 1, then linear fall
    """
    return np.maximum(0, np.minimum((x - a)/(b - a), (c - x)/(c - b)))

def trapezoidal_mf(x, a, b, c, d):
    """
    Trapezoidal Membership Function
    Parameters: a (left start), b (left peak), c (right peak), d (right end)
    Linear rise, plateau, then linear fall
    """
    return np.maximum(0, np.minimum(np.minimum((x - a)/(b - a), 1), (d - x)/(d - c)))

def gaussian_mf(x, mean, sigma):
    """
    Gaussian (Bell-shaped) Membership Function
    Parameters: mean (center), sigma (standard deviation)
    Smooth bell curve centered at mean
    """
    return np.exp(-((x - mean) ** 2) / (2 * sigma ** 2))

def sigmoidal_mf(x, a, c):
    """
    Sigmoidal Membership Function
    Parameters: a (slope), c (center point)
    S-shaped curve for gradual transition
    """
    return 1 / (1 + np.exp(-a * (x - c)))

def bell_mf(x, a, b, c):
    """
    Generalized Bell Membership Function (5th)
    Parameters: a (width), b (slope), c (center)
    More flexible than gaussian with adjustable steepness
    """
    return 1 / (1 + np.abs((x - c) / a) ** (2 * b))

def s_curve_mf(x, a, b):
    """
    S-Curve (Sigmoid) Membership Function (6th)
    Parameters: a (start), b (end)
    Smooth S-shaped transition from 0 to 1
    """
    return np.where(x <= a, 0, 
                    np.where(x >= b, 1, 
                            ((x - a) / (b - a)) ** 2 * (3 - 2 * (x - a) / (b - a))))

def z_curve_mf(x, a, b):
    """
    Z-Curve Membership Function (7th)
    Parameters: a (start), b (end)
    Inverted S-shaped transition from 1 to 0
    """
    return np.where(x <= a, 1,
                    np.where(x >= b, 0,
                            1 - ((x - a) / (b - a)) ** 2 * (3 - 2 * (x - a) / (b - a))))

def pi_curve_mf(x, a, b, c, d):
    """
    Pi-Curve Membership Function (8th)
    Parameters: a, b (rise), c, d (fall)
    Uses S-curve to rise and Z-curve to fall
    """
    rise = s_curve_mf(x, a, b)
    fall = z_curve_mf(x, c, d)
    return np.minimum(rise, fall)

def linear_increase_mf(x, a, b):
    """
    Linear Increasing Membership Function (9th)
    Parameters: a (start), b (end)
    Linear increase from 0 to 1
    """
    return np.maximum(0, np.minimum((x - a) / (b - a), 1))

def linear_decrease_mf(x, a, b):
    """
    Linear Decreasing Membership Function (10th)
    Parameters: a (start), b (end)
    Linear decrease from 1 to 0
    """
    return np.maximum(0, np.minimum((b - x) / (b - a), 1))

# ============================================================================
# GENERATE DATA FOR VISUALIZATION
# ============================================================================

# Generate x values
x = np.linspace(0, 10, 1000)

# Calculate membership values for all 10 functions
triangular = triangular_mf(x, 2, 5, 8)
trapezoidal = trapezoidal_mf(x, 1, 3, 7, 9)
gaussian = gaussian_mf(x, 5, 1.5)
sigmoid = sigmoidal_mf(x, 1, 5)
bell = bell_mf(x, 2, 2, 5)
s_curve = s_curve_mf(x, 2, 8)
z_curve = z_curve_mf(x, 2, 8)
pi_curve = pi_curve_mf(x, 1, 3, 7, 9)
linear_inc = linear_increase_mf(x, 2, 8)
linear_dec = linear_decrease_mf(x, 2, 8)

# ============================================================================
# VISUALIZATION: ALL 10 MEMBERSHIP FUNCTIONS
# ============================================================================

print("\n" + "="*80)
print("FUZZY MEMBERSHIP FUNCTIONS - COMPREHENSIVE VISUALIZATION")
print("="*80)
print("Name: Chanikya Sai Nelapatla")
print("Roll Number: 2022503583")
print("="*80 + "\n")

# Create a figure with 10 subplots (5 rows, 2 columns)
fig, axes = plt.subplots(5, 2, figsize=(14, 16))
fig.suptitle('Fuzzy Membership Functions (Name: Chanikya Sai Nelapatla | Roll: 2022503583)', 
             fontsize=16, fontweight='bold', y=0.995)

# 1. Triangular
axes[0, 0].plot(x, triangular, 'b-', linewidth=2.5, label='Triangular')
axes[0, 0].fill_between(x, triangular, alpha=0.3)
axes[0, 0].set_title('1. Triangular MF (a=2, b=5, c=8)', fontweight='bold')
axes[0, 0].set_xlabel('x'), axes[0, 0].set_ylabel('μ(x)')
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].legend()

# 2. Trapezoidal
axes[0, 1].plot(x, trapezoidal, 'r--', linewidth=2.5, label='Trapezoidal')
axes[0, 1].fill_between(x, trapezoidal, alpha=0.3, color='red')
axes[0, 1].set_title('2. Trapezoidal MF (a=1, b=3, c=7, d=9)', fontweight='bold')
axes[0, 1].set_xlabel('x'), axes[0, 1].set_ylabel('μ(x)')
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].legend()

# 3. Gaussian
axes[1, 0].plot(x, gaussian, 'g-.', linewidth=2.5, label='Gaussian')
axes[1, 0].fill_between(x, gaussian, alpha=0.3, color='green')
axes[1, 0].set_title('3. Gaussian MF (μ=5, σ=1.5)', fontweight='bold')
axes[1, 0].set_xlabel('x'), axes[1, 0].set_ylabel('μ(x)')
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].legend()

# 4. Sigmoidal
axes[1, 1].plot(x, sigmoid, 'm:', linewidth=2.5, label='Sigmoidal')
axes[1, 1].fill_between(x, sigmoid, alpha=0.3, color='magenta')
axes[1, 1].set_title('4. Sigmoidal MF (a=1, c=5)', fontweight='bold')
axes[1, 1].set_xlabel('x'), axes[1, 1].set_ylabel('μ(x)')
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].legend()

# 5. Generalized Bell
axes[2, 0].plot(x, bell, 'c-', linewidth=2.5, label='Generalized Bell')
axes[2, 0].fill_between(x, bell, alpha=0.3, color='cyan')
axes[2, 0].set_title('5. Generalized Bell MF (a=2, b=2, c=5)', fontweight='bold')
axes[2, 0].set_xlabel('x'), axes[2, 0].set_ylabel('μ(x)')
axes[2, 0].grid(True, alpha=0.3)
axes[2, 0].legend()

# 6. S-Curve
axes[2, 1].plot(x, s_curve, 'orange', linewidth=2.5, label='S-Curve')
axes[2, 1].fill_between(x, s_curve, alpha=0.3, color='orange')
axes[2, 1].set_title('6. S-Curve MF (a=2, b=8)', fontweight='bold')
axes[2, 1].set_xlabel('x'), axes[2, 1].set_ylabel('μ(x)')
axes[2, 1].grid(True, alpha=0.3)
axes[2, 1].legend()

# 7. Z-Curve
axes[3, 0].plot(x, z_curve, 'purple', linewidth=2.5, label='Z-Curve')
axes[3, 0].fill_between(x, z_curve, alpha=0.3, color='purple')
axes[3, 0].set_title('7. Z-Curve MF (a=2, b=8)', fontweight='bold')
axes[3, 0].set_xlabel('x'), axes[3, 0].set_ylabel('μ(x)')
axes[3, 0].grid(True, alpha=0.3)
axes[3, 0].legend()

# 8. Pi-Curve
axes[3, 1].plot(x, pi_curve, 'brown', linewidth=2.5, label='Pi-Curve')
axes[3, 1].fill_between(x, pi_curve, alpha=0.3, color='brown')
axes[3, 1].set_title('8. Pi-Curve MF (a=1, b=3, c=7, d=9)', fontweight='bold')
axes[3, 1].set_xlabel('x'), axes[3, 1].set_ylabel('μ(x)')
axes[3, 1].grid(True, alpha=0.3)
axes[3, 1].legend()

# 9. Linear Increasing
axes[4, 0].plot(x, linear_inc, 'teal', linewidth=2.5, label='Linear Inc.')
axes[4, 0].fill_between(x, linear_inc, alpha=0.3, color='teal')
axes[4, 0].set_title('9. Linear Increasing MF (a=2, b=8)', fontweight='bold')
axes[4, 0].set_xlabel('x'), axes[4, 0].set_ylabel('μ(x)')
axes[4, 0].grid(True, alpha=0.3)
axes[4, 0].legend()

# 10. Linear Decreasing
axes[4, 1].plot(x, linear_dec, 'olive', linewidth=2.5, label='Linear Dec.')
axes[4, 1].fill_between(x, linear_dec, alpha=0.3, color='olive')
axes[4, 1].set_title('10. Linear Decreasing MF (a=2, b=8)', fontweight='bold')
axes[4, 1].set_xlabel('x'), axes[4, 1].set_ylabel('μ(x)')
axes[4, 1].grid(True, alpha=0.3)
axes[4, 1].legend()

plt.tight_layout()
plt.savefig('membership_functions.png', dpi=300, bbox_inches='tight')
print("✓ Individual membership functions visualization saved as 'membership_functions.png'\n")
plt.close()

# ============================================================================
# COMBINED VISUALIZATION - ALL FUNCTIONS ON ONE PLOT
# ============================================================================

fig, ax = plt.subplots(figsize=(14, 8))

ax.plot(x, triangular, 'b-', linewidth=2, label='1. Triangular', alpha=0.8)
ax.plot(x, trapezoidal, 'r--', linewidth=2, label='2. Trapezoidal', alpha=0.8)
ax.plot(x, gaussian, 'g-.', linewidth=2, label='3. Gaussian', alpha=0.8)
ax.plot(x, sigmoid, 'm:', linewidth=2, label='4. Sigmoidal', alpha=0.8)
ax.plot(x, bell, 'c-', linewidth=2, label='5. Generalized Bell', alpha=0.8)
ax.plot(x, s_curve, 'orange', linewidth=2, label='6. S-Curve', alpha=0.8)
ax.plot(x, z_curve, 'purple', linewidth=2, label='7. Z-Curve', alpha=0.8)
ax.plot(x, pi_curve, 'brown', linewidth=2, label='8. Pi-Curve', alpha=0.8)
ax.plot(x, linear_inc, 'teal', linewidth=2, label='9. Linear Inc.', alpha=0.8)
ax.plot(x, linear_dec, 'olive', linewidth=2, label='10. Linear Dec.', alpha=0.8)

ax.set_xlabel('x (Input Domain)', fontsize=12, fontweight='bold')
ax.set_ylabel('Degree of Membership μ(x)', fontsize=12, fontweight='bold')
ax.set_title('All 10 Fuzzy Membership Functions Combined\nName: Chanikya Sai Nelapatla | Roll: 2022503583', 
             fontsize=14, fontweight='bold')
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('all_membership_functions_combined.png', dpi=300, bbox_inches='tight')
print("✓ Combined membership functions visualization saved as 'all_membership_functions_combined.png'\n")
plt.close()

# ============================================================================
# SUMMARY TABLE
# ============================================================================

print("="*80)
print("MEMBERSHIP FUNCTIONS SUMMARY")
print("="*80)
print("\nList of 10 Fuzzy Membership Functions Implemented:")
print("-" * 80)
print("1. TRIANGULAR MF          - Linear rise and fall (a=2, b=5, c=8)")
print("2. TRAPEZOIDAL MF         - Linear rise, plateau, linear fall (a=1, b=3, c=7, d=9)")
print("3. GAUSSIAN MF            - Bell-shaped curve (μ=5, σ=1.5)")
print("4. SIGMOIDAL MF           - S-shaped smooth transition (a=1, c=5)")
print("5. GENERALIZED BELL MF    - Flexible bell shape (a=2, b=2, c=5)")
print("6. S-CURVE MF             - Smooth increasing transition (a=2, b=8)")
print("7. Z-CURVE MF             - Smooth decreasing transition (a=2, b=8)")
print("8. PI-CURVE MF            - Rise then fall combination (a=1, b=3, c=7, d=9)")
print("9. LINEAR INCREASING MF   - Linear rise from 0 to 1 (a=2, b=8)")
print("10. LINEAR DECREASING MF  - Linear fall from 1 to 0 (a=2, b=8)")
print("-" * 80)
print("\nKey Characteristics:")
print("  • All functions map input values to membership degree in range [0, 1]")
print("  • Each function has different smoothness and transition properties")
print("  • Used in fuzzy logic systems for decision-making and control")
print("  • Suitable for modeling linguistic variables and fuzzy rules")
print("="*80)
print("Program executed successfully!")
print("Author: Chanikya Sai Nelapatla")
print("Roll Number: 2022503583")
print("="*80 + "\n")
