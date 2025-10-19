import pandas as pd                      # For reading CSV files
import matplotlib.pyplot as plt          # For plotting
import matplotlib.animation as animation # For animation
import glob                              # For finding files using patterns
import os                                # For file path handling (optional but nice)

# 🔍 Step 1: Find and sort all CSV files
csv_files = sorted(
    glob.glob("histogram_*.csv"),             # Find all files matching pattern like step_0.csv, step_1.csv, etc.
    key=lambda x: int(x.split("_")[1].split(".")[0])  # Sort by frame number (extract number from filename)
)

# 🖼️ Step 2: Setup the plot
fig, ax = plt.subplots()                 # Create a figure and axes for plotting
bar_container = None                     # This will hold the bar plot object between frames

# 🔧 Step 3: Initialize the plot (blank bars)
def init():
    global bar_container
    df = pd.read_csv(csv_files[0])       # Read the first frame to get the number of bins
    x = df['v']
    y = df['fraction']
    bar_container = ax.bar(x, y)         # Create the bar chart
    ax.set_ylim(0, max(y)*2.0)           # Set y-axis limit slightly higher than initial max
    ax.set_xlabel("Speed")
    ax.set_ylabel("Particle Fraction")
    ax.set_title("Speed Histogram Over Time")
    return bar_container                 # Return the bars for the animation framework

# 🔄 Step 4: Update function for each frame
def update(frame):
    df = pd.read_csv(csv_files[frame])   # Load the CSV for the current frame
    y = df['fraction']
    for bar, height in zip(bar_container, y):
        bar.set_height(height)           # Update the height of each bar
    ax.set_ylim(0, max(y)*1.2)           # Adjust y-limits if needed (optional)
    ax.set_title(f"Speed Histogram – Frame {frame}")
    return bar_container

# 🎥 Step 5: Create the animation
ani = animation.FuncAnimation(
    fig, update, frames=len(csv_files), init_func=init,
    blit=False, interval=100       # 100 ms between frames = 10 fps
)

# 👀 Step 6: Show it
plt.show()

# 💾 (Optional) Save to video
# ani.save("velocity_histogram.mp4", fps=10, dpi=150)