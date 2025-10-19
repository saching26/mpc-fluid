#!/usr/bin/env python3
"""
Simple test script to verify LAMMPS files and provide OVITO instructions.
"""

import os
import sys

def check_files():
    """Check if LAMMPS files exist and are valid."""
    files = [
        "colloid_trajectory.lammpstrj",
        "bead_trajectory.lammpstrj", 
        "com_trajectory.lammpstrj"
    ]
    
    print("=== Checking Generated Files ===")
    for file in files:
        if os.path.exists(file):
            size = os.path.getsize(file)
            print(f"✓ {file} ({size:,} bytes)")
        else:
            print(f"✗ {file} (not found)")
    
    print()

def show_ovito_instructions():
    """Show OVITO setup and usage instructions."""
    print("=== OVITO Setup Instructions ===")
    print()
    print("1. INSTALL OVITO ON WINDOWS:")
    print("   - Go to: https://ovito.org/download/")
    print("   - Download Windows version")
    print("   - Install on Windows")
    print()
    print("2. COPY FILES TO WINDOWS:")
    print("   - Open Windows File Explorer")
    print("   - Navigate to: \\\\wsl$\\Ubuntu\\home\\sachin\\mpc-fluid\\")
    print("   - Copy *.lammpstrj files to Windows Desktop")
    print()
    print("3. OPEN IN OVITO:")
    print("   - Open OVITO on Windows")
    print("   - File → Open → colloid_trajectory.lammpstrj")
    print()
    print("4. ADD VISUALIZATION MODIFICATIONS:")
    print("   - Color coding: Add modification → Color coding → Color by atom type")
    print("     (Type 1 = COM, Type 2 = Beads)")
    print("   - Bonds: Add modification → Bonds → Set cutoff distance (~3.0)")
    print("   - Trajectory lines: Add modification → Trajectory lines")
    print()
    print("5. CUSTOMIZE DISPLAY:")
    print("   - Adjust camera angle")
    print("   - Change colors and sizes")
    print("   - Add slice modifications")
    print()

def show_file_info():
    """Show information about the generated files."""
    print("=== File Information ===")
    print()
    print("Generated files:")
    print("- colloid_trajectory.lammpstrj: Complete trajectory (COM + 16 beads)")
    print("- bead_trajectory.lammpstrj: Bead positions only (16 beads)")
    print("- com_trajectory.lammpstrj: Center of mass only")
    print("- trajectory_data.csv: All data in CSV format")
    print()
    print("LAMMPS format features:")
    print("- Atom types: Type 1 = COM, Type 2 = Beads")
    print("- Box bounds: 0.0 to 900.0 in X and Y")
    print("- Periodic boundary conditions")
    print("- 2000 timesteps (if full simulation)")
    print()

if __name__ == "__main__":
    print("=== OVITO Visualization Test ===")
    print()
    
    check_files()
    show_file_info()
    show_ovito_instructions()
    
    print("=== Quick Commands ===")
    print("To run full simulation: ./colloid_sim")
    print("To check files: ls -la *.lammpstrj")
    print("To view file content: head -20 colloid_trajectory.lammpstrj")
    print()
    print("Setup complete! Install OVITO on Windows and copy the files.") 