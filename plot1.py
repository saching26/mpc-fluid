import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def read_csv_file(file_path):
    """Read CSV file and return voltage data"""
    try:
        # Read the CSV file
        df = pd.read_csv(file_path)
        
        # Extract voltage data (second column)
        voltage_data = df.iloc[:, 1].values
        
        return voltage_data
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None

def plot_voltage_comparison():
    """Plot G01 voltage vs G02 voltage"""
    
    # File paths
    g01_file = r"c:\Users\ghong\OneDrive\Desktop\G01.CSV"
    g02_file = r"c:\Users\ghong\AppData\Local\Temp\60f38975-87ae-4f75-9e88-b2eeab5c7e79_Fw_ NMR Data.zip.Fw_ NMR Data.zip\G02.CSV"
    
    # Read voltage data from both files
    print("Reading G01.CSV...")
    g01_voltage = read_csv_file(g01_file)
    
    print("Reading G02.CSV...")
    g02_voltage = read_csv_file(g02_file)
    
    if g01_voltage is None or g02_voltage is None:
        print("Failed to read one or both files")
        return
    
    # Check if both datasets have the same length
    if len(g01_voltage) != len(g02_voltage):
        print(f"Warning: Different number of data points - G01: {len(g01_voltage)}, G02: {len(g02_voltage)}")
        # Use the shorter length
        min_length = min(len(g01_voltage), len(g02_voltage))
        g01_voltage = g01_voltage[:min_length]
        g02_voltage = g02_voltage[:min_length]
    
    print(f"Plotting {len(g01_voltage)} data points")
    
    # Create the plot
    plt.figure(figsize=(12, 8))
    
    # Create subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: G01 vs G02 voltage (scatter plot)
    ax1.scatter(g01_voltage, g02_voltage, alpha=0.6, s=1)
    ax1.set_xlabel('G01 Voltage (V)')
    ax1.set_ylabel('G02 Voltage (V)')
    ax1.set_title('G01 vs G02 Voltage Readings')
    ax1.grid(True, alpha=0.3)
    
    # Add correlation coefficient
    correlation = np.corrcoef(g01_voltage, g02_voltage)[0, 1]
    ax1.text(0.05, 0.95, f'Correlation: {correlation:.4f}', 
              transform=ax1.transAxes, bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.8))
    
    # Plot 2: Time series comparison
    time_points = np.arange(len(g01_voltage))
    ax2.plot(time_points, g01_voltage, label='G01 Voltage', alpha=0.7)
    ax2.plot(time_points, g02_voltage, label='G02 Voltage', alpha=0.7)
    ax2.set_xlabel('Data Point Index')
    ax2.set_ylabel('Voltage (V)')
    ax2.set_title('Time Series Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Print some statistics
    print(f"\nData Statistics:")
    print(f"G01 Voltage - Mean: {np.mean(g01_voltage):.6f} V, Std: {np.std(g01_voltage):.6f} V")
    print(f"G02 Voltage - Mean: {np.mean(g02_voltage):.6f} V, Std: {np.std(g02_voltage):.6f} V")
    print(f"Correlation coefficient: {correlation:.6f}")
    
    # Check for scaling relationship
    if correlation > 0.9:  # High correlation suggests scaling relationship
        # Try to find scaling factor
        scaling_factor = np.mean(g02_voltage) / np.mean(g01_voltage)
        print(f"Possible scaling factor (G02/G01): {scaling_factor:.2f}")

if __name__ == "__main__":
    plot_voltage_comparison()