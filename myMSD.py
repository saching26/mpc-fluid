import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

# Read the file manually to handle custom separator
time = []
msd = []

with open("log_MSD_avg.txt", "r") as f:
    next(f)  # skip the header line
    for line in f:
        if ':' in line:
            t_str, msd_str = line.strip().split(' : ')
            time.append(float(t_str))
            msd.append(float(msd_str))

time = np.array(time)
msd = np.array(msd)

# Pick the linear region for fitting
mask = time > 1.0
time_fit = time[mask]
msd_fit = msd[mask]

# Linear regression
slope, intercept, r_value, p_value, std_err = linregress(time_fit, msd_fit)
D = slope / 4  # MSD = 4Dt

# Print results
print(f"Slope: {slope:.6f}")
print(f"Diffusion coefficient D ≈ {D:.6f}")
print(f"R²: {r_value**2:.4f}")

# Plot
plt.figure(figsize=(8,5))
# plt.xscale("log")
# plt.yscale("log")
plt.plot(time, msd, 'b.-', label='Averaged MSD data')
plt.plot(time_fit, slope * time_fit, 'r--', label=f'Linear fit\nd ≈ {D:.5f}')
plt.xlabel('Time')
plt.ylabel('avg_MSD')
plt.title('Mean Squared Displacement (Averaged over 40 runs)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
