import numpy as np
import matplotlib.pyplot as plt

def triangular_mf(x, a, b, c):
    """Triangular membership function"""
    return np.maximum(0, np.minimum((x - a)/(b - a), (c - x)/(c - b)))

def trapezoidal_mf(x, a, b, c, d):
    """Trapezoidal membership function"""
    return np.maximum(0, np.minimum(np.minimum((x - a)/(b - a), 1), (d - x)/(d - c)))

def gaussian_mf(x, mean, sigma):
    """Gaussian membership function"""
    return np.exp(-((x - mean) ** 2) / (2 * sigma ** 2))

def sigmoidal_mf(x, a, c):
    """Sigmoidal membership function"""
    return 1 / (1 + np.exp(-a * (x - c)))

# Generate x values
x = np.linspace(0, 10, 1000)

# Calculate membership values
triangular = triangular_mf(x, 2, 5, 8)
trapezoidal = trapezoidal_mf(x, 1, 3, 7, 9)
gaussian = gaussian_mf(x, 5, 1.5)
sigmoid = sigmoidal_mf(x, 1, 5)

# Create the plot
plt.figure(figsize=(12, 6))
plt.plot(x, triangular, 'b-', linewidth=2, label='Triangular (a=2, b=5, c=8)')
plt.plot(x, trapezoidal, 'r--', linewidth=2, label='Trapezoidal (a=1, b=3, c=7, d=9)')
plt.plot(x, gaussian, 'g-.', linewidth=2, label='Gaussian (mean=5, σ=1.5)')
plt.plot(x, sigmoid, 'm:', linewidth=2, label='Sigmoidal (a=1, c=5)')

# Add labels and title
plt.xlabel('x')
plt.ylabel('Degree of Membership (μ(x))')
plt.title('Common Fuzzy Membership Functions')
plt.legend()
plt.grid(True, alpha=0.3)

# Save the figure
plt.savefig('membership_functions.png', dpi=300, bbox_inches='tight')
plt.show()
