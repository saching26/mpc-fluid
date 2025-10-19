import matplotlib.pyplot as plt
import numpy as np

# Read the momentum log file
data = np.loadtxt('cell_momentum_log.txt', skiprows=1)  # Skip header row

# Extract columns
timestep = data[:, 0]
time = data[:, 1]
momentum_x = data[:, 2]
momentum_y = data[:, 3]

# Create the plot
plt.figure(figsize=(10, 6))
plt.plot(time, momentum_x, 'b-', linewidth=1)
plt.xlabel('Time')
plt.ylabel('Momentum X Component')
plt.title('Momentum X Component vs Time (Cell 0)')
plt.grid(True, alpha=0.3)

# Optional: Add some statistics
mean_momentum_x = np.mean(momentum_x)
std_momentum_x = np.std(momentum_x)
plt.axhline(y=mean_momentum_x, color='r', linestyle='--', alpha=0.7, 
           label=f'Mean: {mean_momentum_x:.3f}')
plt.axhline(y=mean_momentum_x + std_momentum_x, color='orange', linestyle=':', alpha=0.7,
           label=f'Mean ± 1σ: ±{std_momentum_x:.3f}')
plt.axhline(y=mean_momentum_x - std_momentum_x, color='orange', linestyle=':', alpha=0.7)

plt.legend()
plt.tight_layout()

# Save the plot
plt.savefig('momentum_x_vs_time.png', dpi=300, bbox_inches='tight')
plt.show()

# Print some statistics
print(f"Time range: {time[0]:.4f} to {time[-1]:.4f}")
print(f"Momentum X range: {np.min(momentum_x):.3f} to {np.max(momentum_x):.3f}")
print(f"Mean momentum X: {mean_momentum_x:.3f}")
print(f"Std deviation momentum X: {std_momentum_x:.3f}")
print(f"Number of data points: {len(time)}")
