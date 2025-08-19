import matplotlib.pyplot as plt
import json
import sys
import os

def plot_speed_vs_collisions(results_file):
    """Plot obstacle speed vs. collision count from results file"""
    # Check if file exists
    if not os.path.exists(results_file):
        print(f"Error: Results file '{results_file}' not found.")
        return
    
    # Load results from file
    try:
        with open(results_file, 'r') as f:
            results = json.load(f)
    except json.JSONDecodeError:
        print(f"Error: Could not parse JSON from '{results_file}'.")
        return
    except Exception as e:
        print(f"Error reading file: {e}")
        return
    
    # Extract speeds and collision counts
    speeds = [float(speed) for speed in results.keys()]
    collisions = [results[speed] for speed in results.keys()]
    
    # Sort by speed
    speeds, collisions = zip(*sorted(zip(speeds, collisions)))
    
    # Create the plot
    plt.figure(figsize=(10, 6))
    plt.plot(speeds, collisions, 'o-', linewidth=2, markersize=8)
    plt.xlabel('Obstacle Speed')
    plt.ylabel('Average Collision Count')
    plt.title('Obstacle Speed vs. Average Collision Count')
    plt.grid(True)
    
    # Add data points as text
    for i, (speed, collision) in enumerate(zip(speeds, collisions)):
        plt.annotate(f'{collision:.2f}', 
                     (speed, collision),
                     textcoords="offset points", 
                     xytext=(0, 10), 
                     ha='center')
    
    # Save the plot
    output_file = 'speed_vs_collisions.png'
    plt.savefig(output_file)
    print(f"Plot saved to {output_file}")
    
    # Show the plot
    plt.show()

def save_results_to_file(results, output_file='level3_results.json'):
    """Save Level 3 test results to a JSON file"""
    # Convert float keys to strings for JSON serialization
    results_str_keys = {str(k): v for k, v in results.items()}
    
    with open(output_file, 'w') as f:
        json.dump(results_str_keys, f, indent=4)
    
    print(f"Results saved to {output_file}")

def main():
    """Main function to handle command line arguments"""
    if len(sys.argv) < 2:
        print("Usage: python visualize_results.py <results_file>")
        print("Example: python visualize_results.py level3_results.json")
        return
    
    results_file = sys.argv[1]
    plot_speed_vs_collisions(results_file)

if __name__ == "__main__":
    main()