import numpy as np
import matplotlib.pyplot as plt

data = np.loadtxt('cell_momentum_avg.txt', skiprows=1)

time = data[:, 1]
avg_momentum_x = data[:, 2]

plt.figure(figsize=(10, 6))
plt.plot(time, avg_momentum_x, 'k-', linewidth=1.2)
plt.xlabel('Time')
plt.ylabel('Average momentum x-component')
plt.title('Average momentum x-component vs Time (cell)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('avg_momentum_vs_time.png', dpi=300, bbox_inches='tight')
plt.show()

