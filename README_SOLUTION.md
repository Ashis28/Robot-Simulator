# Autonomous Robot Navigation Solution

This solution implements an autonomous robot navigation system that can navigate to goals in different corners of the environment while avoiding obstacles. The robot uses computer vision to detect obstacles and a potential field approach for path planning.

## Features

- **Image Processing**: Uses OpenCV to detect green obstacles from captured images
- **Path Planning**: Implements a potential field algorithm for obstacle avoidance
- **Collision Avoidance**: Includes emergency stop when obstacles are too close
- **Goal Setting**: Can navigate to any of the four corners (NE, NW, SE, SW)
- **Testing Modes**: Supports testing with static obstacles (Level 1), moving obstacles (Level 2), and variable obstacle speeds (Level 3)

## Requirements

- Python 3.7+
- OpenCV (`opencv-python`)
- NumPy
- Pillow
- Requests
- Websockets

Install the required packages:

```bash
pip install opencv-python numpy pillow requests websockets
```

## Running the Simulator

1. Start the simulator server:

```bash
python server.py
```

2. Open the simulator in your web browser by navigating to http://localhost:5000

## Running the Autonomous Navigation

The `robot_navigation.py` script provides several modes for testing the autonomous navigation:

### Level 1: Static Obstacles

Test navigation to all four corners with static obstacles:

```bash
python robot_navigation.py --mode level1
```

### Level 2: Moving Obstacles

Test navigation with moving obstacles (default speed 0.05):

```bash
python robot_navigation.py --mode level2
```

You can specify a different obstacle speed:

```bash
python robot_navigation.py --mode level2 --speed 0.1
```

### Level 3: Speed Test

Run tests with multiple obstacle speeds and measure collision counts:

```bash
python robot_navigation.py --mode level3
```

### Single Corner Test

Test navigation to a specific corner:

```bash
python robot_navigation.py --mode single --corner NE
```

Replace `NE` with `NW`, `SE`, or `SW` to test different corners.

## How It Works

1. The robot captures an image from its current position
2. The image is processed to detect obstacles (green objects)
3. A potential field algorithm calculates attractive forces towards the goal and repulsive forces from obstacles
4. The robot moves along the path determined by these forces
5. If an obstacle is detected too close, an emergency stop is triggered
6. The process repeats until the goal is reached

## Performance Evaluation

The script reports the number of collisions for each navigation test and calculates the average. For Level 3 tests, it generates data on obstacle speed vs. collision count, which can be used to create a graph.

## Troubleshooting

- If the robot gets stuck, it will automatically recapture and replan after 5 seconds
- A timeout of 120 seconds is set for each navigation attempt
- If the WebSocket connection fails, check that the simulator server is running