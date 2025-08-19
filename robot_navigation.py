import asyncio
import json
import base64
import time
import math
import random
import numpy as np
import cv2
import websockets
import requests
from io import BytesIO
from PIL import Image

# Configuration
WEBSOCKET_URL = "ws://localhost:8080"
API_URL = "http://localhost:5000"
CORNERS = {
    "NE": (45, -45),
    "NW": (-45, -45),
    "SE": (45, 45),
    "SW": (-45, 45)
}

class RobotNavigator:
    def __init__(self):
        self.websocket = None
        self.position = {'x': 0, 'y': 0, 'z': 0}
        self.goal = None
        self.obstacles = []
        self.collision_count = 0
        self.moving = False
        self.goal_reached = False
        self.last_image = None
        self.last_image_time = 0
        self.last_move_time = 0
        self.move_cooldown = 0.5  # seconds between moves
        self.capture_cooldown = 1.0  # seconds between captures
        self.path = []
        self.current_path_index = 0
        
    async def connect(self):
        """Connect to the WebSocket server"""
        print("Connecting to WebSocket server...")
        self.websocket = await websockets.connect(WEBSOCKET_URL)
        print("Connected to WebSocket server")
        
    async def listen(self):
        """Listen for messages from the WebSocket server"""
        async for message in self.websocket:
            await self.handle_message(message)
            
    async def handle_message(self, message):
        """Handle messages from the WebSocket server"""
        data = json.loads(message)
        print(f"Received: {data['type']}")
        
        if data['type'] == "collision":
            await self.handle_collision()

            
        elif data['type'] == "capture_image_response":
            # Process the captured image
            image_data = data['image']
            self.position = data['position']
            self.last_image_time = time.time()
            
            # Convert base64 to image
            image_data = image_data.split(',')[1]  # Remove data URL prefix
            image_bytes = base64.b64decode(image_data)
            self.last_image = Image.open(BytesIO(image_bytes))
            
            # Process image to detect obstacles
            await self.process_image()
            
            # Check for close obstacles and perform emergency stop if needed
            for obstacle in self.obstacles:
                if obstacle['distance'] < 3:  # If obstacle is very close
                    await self.emergency_stop()
                    break
            
        elif data['type'] == "confirmation":
            if "Arrived at target" in data.get('message', ''):
                self.moving = False
                self.position = data.get('position', self.position)
                print(f"Arrived at position: {self.position}")
                
                # Check if we've reached the goal
                if self.goal and self.is_near_goal():
                    print("Goal reached!")
                    self.goal_reached = True
                else:
                    # Continue following path
                    await self.follow_path()
            
        elif data['type'] == "goal_reached":
            self.goal_reached = True
            self.position = data.get('position', self.position)
            print(f"Goal reached at position: {self.position}")
            
    def is_near_goal(self):
        """Check if the robot is near the goal"""
        if not self.goal:
            return False
        
        dx = self.position['x'] - self.goal['x']
        dz = self.position['z'] - self.goal['z']
        distance = math.sqrt(dx*dx + dz*dz)
        return distance < 5  # Consider within 5 units as reached
    
    async def set_goal(self, corner=None, x=None, z=None):
        """Set the goal position"""
        if corner and corner in CORNERS:
            x, z = CORNERS[corner]
        
        if x is not None and z is not None:
            payload = {"x": x, "z": z}
            self.goal = {"x": x, "y": 0, "z": z}
        else:
            # Default to NE corner
            x, z = CORNERS["NE"]
            payload = {"corner": "NE"}
            self.goal = {"x": x, "y": 0, "z": z}
        
        response = requests.post(f"{API_URL}/goal", json=payload)
        print(f"Set goal: {response.json()}")
        self.goal_reached = False
        
    async def move_to(self, x, z):
        """Move to an absolute position"""
        if self.moving or time.time() - self.last_move_time < self.move_cooldown:
            return
        
        payload = {"x": x, "z": z}
        response = requests.post(f"{API_URL}/move", json=payload)
        print(f"Move to ({x}, {z}): {response.json()}")
        self.moving = True
        self.last_move_time = time.time()
        
    async def move_relative(self, turn, distance):
        """Move relative to current position and orientation"""
        if self.moving or time.time() - self.last_move_time < self.move_cooldown:
            return
        
        payload = {"turn": turn, "distance": distance}
        response = requests.post(f"{API_URL}/move_rel", json=payload)
        print(f"Move relative (turn={turn}, distance={distance}): {response.json()}")
        self.moving = True
        self.last_move_time = time.time()
        
    async def stop(self):
        """Stop the robot"""
        response = requests.post(f"{API_URL}/stop")
        print(f"Stop: {response.json()}")
        self.moving = False
        
    async def capture_image(self):
        """Capture an image from the robot's camera"""
        if time.time() - self.last_image_time < self.capture_cooldown:
            return
        
        response = requests.post(f"{API_URL}/capture")
        print("Capture image requested")
        
    async def reset(self):
        """Reset the simulation"""
        response = requests.post(f"{API_URL}/reset")
        print(f"Reset: {response.json()}")
        self.position = {'x': 0, 'y': 0, 'z': 0}
        self.collision_count = 0
        self.moving = False
        self.goal_reached = False
        self.path = []
        self.current_path_index = 0
        
    async def process_image(self):
        """Process the captured image to detect obstacles"""
        if self.last_image is None:
            return
        
        # Convert PIL image to OpenCV format
        img = np.array(self.last_image)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        # Resize for faster processing
        img = cv2.resize(img, (640, 480))
        
        # Convert to HSV for better color segmentation
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Define range for green color (obstacles are green in the simulator)
        lower_green = np.array([40, 50, 50])
        upper_green = np.array([80, 255, 255])
        
        # Create a mask for green color
        mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # Find contours in the mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Clear previous obstacles
        self.obstacles = []
        
        # Process each contour
        for contour in contours:
            # Filter small contours (noise)
            if cv2.contourArea(contour) < 100:
                continue
                
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate center of contour
            center_x = x + w/2
            center_y = y + h/2
            
            # Normalize coordinates (0-1)
            norm_x = center_x / img.shape[1]
            norm_y = center_y / img.shape[0]
            
            # Convert to angle from center of view
            # Assuming FOV is about 90 degrees
            angle_x = (norm_x - 0.5) * 90
            
            # Estimate distance based on size
            # Larger objects are closer
            size = w * h
            distance = 20 / (size / 1000)  # Adjust this formula based on testing
            distance = min(max(distance, 1), 30)  # Clamp between 1 and 30
            
            # Calculate world coordinates (approximate)
            # Robot's forward direction is negative Z in the simulator
            world_x = self.position['x'] + distance * math.sin(math.radians(angle_x))
            world_z = self.position['z'] - distance * math.cos(math.radians(angle_x))
            
            # Add to obstacles list
            self.obstacles.append({
                'x': world_x,
                'y': 2,  # Obstacles are at y=2 in the simulator
                'z': world_z,
                'size': size,
                'distance': distance,
                'angle': angle_x
            })
        
        print(f"Detected {len(self.obstacles)} obstacles")
        
        # Optional: Save processed image for debugging
        # cv2.imwrite('processed_image.jpg', img)
    
    async def plan_path(self):
        """Plan a path to the goal using graph-based pathfinding with A* algorithm"""
        if not self.goal:
            self.path = []
            self.current_path_index = 0
            return
            
        # If no obstacles detected, move directly towards the goal
        if not self.obstacles:
            self.path = [self.goal]
            self.current_path_index = 0
            return
        
        # Current position
        current_pos = self.position
        
        # Create a grid representation of the environment
        grid_size = 5  # Size of each grid cell
        grid_dim = 20  # Number of cells in each direction (total grid is grid_dim x grid_dim)
        grid_offset = grid_dim * grid_size / 2  # Offset to center the grid
        
        # Initialize grid (0 = free, 1 = obstacle)
        grid = [[0 for _ in range(grid_dim)] for _ in range(grid_dim)]
        
        # Mark obstacles in the grid
        for obstacle in self.obstacles:
            # Convert world coordinates to grid coordinates
            grid_x = int((obstacle['x'] + grid_offset) / grid_size)
            grid_z = int((obstacle['z'] + grid_offset) / grid_size)
            
            # Ensure coordinates are within grid bounds
            if 0 <= grid_x < grid_dim and 0 <= grid_z < grid_dim:
                # Mark the obstacle and surrounding cells
                for dx in range(-1, 2):
                    for dz in range(-1, 2):
                        nx, nz = grid_x + dx, grid_z + dz
                        if 0 <= nx < grid_dim and 0 <= nz < grid_dim:
                            grid[nx][nz] = 1
        
        # Convert current position to grid coordinates
        start_x = int((current_pos['x'] + grid_offset) / grid_size)
        start_z = int((current_pos['z'] + grid_offset) / grid_size)
        start_x = max(0, min(start_x, grid_dim - 1))  # Ensure within bounds
        start_z = max(0, min(start_z, grid_dim - 1))  # Ensure within bounds
        
        # Convert goal position to grid coordinates
        goal_x = int((self.goal['x'] + grid_offset) / grid_size)
        goal_z = int((self.goal['z'] + grid_offset) / grid_size)
        goal_x = max(0, min(goal_x, grid_dim - 1))  # Ensure within bounds
        goal_z = max(0, min(goal_z, grid_dim - 1))  # Ensure within bounds
        
        # A* pathfinding algorithm
        def heuristic(a, b):
            return abs(a[0] - b[0]) + abs(a[1] - b[1])  # Manhattan distance
        
        def a_star(start, goal, grid):
            # Possible movements: up, right, down, left, and diagonals
            directions = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
            
            open_set = [(0, start)]
            came_from = {}
            g_score = {start: 0}
            f_score = {start: heuristic(start, goal)}
            open_set_hash = {start}
            
            while open_set:
                # Get node with lowest f_score
                current = min(open_set, key=lambda x: x[0])[1]
                
                # If we reached the goal
                if current == goal:
                    # Reconstruct path
                    path = []
                    while current in came_from:
                        path.append(current)
                        current = came_from[current]
                    path.append(start)
                    path.reverse()
                    return path
                
                # Remove current from open set
                open_set.remove((f_score.get(current, float('inf')), current))
                open_set_hash.remove(current)
                
                # Check all neighbors
                for dx, dz in directions:
                    neighbor = (current[0] + dx, current[1] + dz)
                    
                    # Check if valid position (within grid and not an obstacle)
                    if (0 <= neighbor[0] < grid_dim and 
                        0 <= neighbor[1] < grid_dim and 
                        grid[neighbor[0]][neighbor[1]] == 0):
                        
                        # Calculate tentative g_score
                        # Diagonal movement costs more
                        if dx != 0 and dz != 0:
                            tentative_g = g_score.get(current, float('inf')) + 1.414  # sqrt(2)
                        else:
                            tentative_g = g_score.get(current, float('inf')) + 1
                        
                        # If this path is better than any previous one
                        if tentative_g < g_score.get(neighbor, float('inf')):
                            # Update path and scores
                            came_from[neighbor] = current
                            g_score[neighbor] = tentative_g
                            f_score[neighbor] = tentative_g + heuristic(neighbor, goal)
                            
                            # Add to open set if not already there
                            if neighbor not in open_set_hash:
                                open_set.append((f_score[neighbor], neighbor))
                                open_set_hash.add(neighbor)
            
            # No path found, return empty path
            return []
        
        # Find path in grid coordinates
        grid_path = a_star((start_x, start_z), (goal_x, goal_z), grid)
        
        # If no path found, use potential field for local navigation
        if not grid_path:
            print("No path found using A*, falling back to potential field")
            # Parameters for potential field
            goal_attraction = 1.0
            obstacle_repulsion = 15.0  # Increased repulsion
            obstacle_influence_distance = 15.0
            
            # Calculate vector to goal (attractive force)
            goal_vector = {
                'x': self.goal['x'] - current_pos['x'],
                'z': self.goal['z'] - current_pos['z']
            }
            
            # Normalize goal vector
            goal_distance = math.sqrt(goal_vector['x']**2 + goal_vector['z']**2)
            if goal_distance > 0:
                goal_vector['x'] /= goal_distance
                goal_vector['z'] /= goal_distance
            
            # Scale by attraction factor
            goal_vector['x'] *= goal_attraction
            goal_vector['z'] *= goal_attraction
            
            # Initialize resultant force
            resultant_force = {'x': goal_vector['x'], 'z': goal_vector['z']}
            
            # Add repulsive forces from obstacles
            for obstacle in self.obstacles:
                # Vector from obstacle to robot
                obstacle_vector = {
                    'x': current_pos['x'] - obstacle['x'],
                    'z': current_pos['z'] - obstacle['z']
                }
                
                # Distance to obstacle
                obstacle_distance = math.sqrt(obstacle_vector['x']**2 + obstacle_vector['z']**2)
                
                # Only consider obstacles within influence distance
                if obstacle_distance < obstacle_influence_distance:
                    # Normalize obstacle vector
                    if obstacle_distance > 0:
                        obstacle_vector['x'] /= obstacle_distance
                        obstacle_vector['z'] /= obstacle_distance
                    
                    # Scale repulsive force inversely with distance
                    # Closer obstacles have stronger repulsion
                    repulsion_factor = obstacle_repulsion * (1.0 - obstacle_distance / obstacle_influence_distance)
                    
                    # Add to resultant force
                    resultant_force['x'] += obstacle_vector['x'] * repulsion_factor
                    resultant_force['z'] += obstacle_vector['z'] * repulsion_factor
            
            # Calculate next waypoint based on resultant force
            next_waypoint = {
                'x': current_pos['x'] + resultant_force['x'] * 5,  # Scale step size
                'y': 0,
                'z': current_pos['z'] + resultant_force['z'] * 5
            }
            
            # Set the path to just this next waypoint
            self.path = [next_waypoint]
            self.current_path_index = 0
            
            print(f"Planned path to: ({next_waypoint['x']:.2f}, {next_waypoint['z']:.2f}) using potential field")
        else:
            # Convert grid path to world coordinates
            world_path = []
            for grid_x, grid_z in grid_path:
                # Skip the starting position
                if grid_x == start_x and grid_z == start_z:
                    continue
                    
                # Convert grid coordinates to world coordinates
                world_x = (grid_x * grid_size) - grid_offset
                world_z = (grid_z * grid_size) - grid_offset
                
                world_path.append({
                    'x': world_x,
                    'y': 0,
                    'z': world_z
                })
            
            # If path is too long, simplify it by taking every nth point
            if len(world_path) > 5:
                simplified_path = [world_path[i] for i in range(0, len(world_path), len(world_path) // 5 + 1)]
                # Always include the last point (closest to goal)
                if world_path and simplified_path and simplified_path[-1] != world_path[-1]:
                    simplified_path.append(world_path[-1])
                world_path = simplified_path
            
            # Set the path
            self.path = world_path
            self.current_path_index = 0
            
            print(f"Planned path with {len(self.path)} waypoints using A* algorithm")
            for i, waypoint in enumerate(self.path):
                print(f"  Waypoint {i+1}: ({waypoint['x']:.2f}, {waypoint['z']:.2f})")
        
        print(f"Goal is at: ({self.goal['x']:.2f}, {self.goal['z']:.2f})")
        print(f"Current position: ({current_pos['x']:.2f}, {current_pos['z']:.2f})")
        print(f"Detected {len(self.obstacles)} obstacles influencing path")
    
    async def follow_path(self):
        """Follow the planned path"""
        if not self.path or self.current_path_index >= len(self.path):
            print("No path to follow or end of path reached")
            return
        
        # Get the next waypoint
        waypoint = self.path[self.current_path_index]
        
        # Move to the waypoint
        await self.move_to(waypoint['x'], waypoint['z'])
        
        # Increment path index for next call
        self.current_path_index += 1
    
    async def handle_collision(self):
        """Handle collision by stopping, backing up, turning, and recalculating path"""
        self.collision_count += 1
        self.moving = False
        print(f"Collision detected! Count: {self.collision_count}")
        
        # Stop immediately
        await self.stop()
        await asyncio.sleep(0.5)
        
        # Back away from the obstacle
        await self.move_relative(180, 5)  # Turn 180 degrees and move 5 units
        await asyncio.sleep(1)
        
        # Capture image to update obstacle information
        await self.capture_image()
        await asyncio.sleep(1)
        
        # Recalculate path using A* algorithm
        print("Recalculating path after collision...")
        await self.plan_path()
        
        # If we've had multiple collisions in the same area, try a more drastic approach
        if self.collision_count > 3:
            print(f"Multiple collisions detected ({self.collision_count}). Taking more drastic evasive action.")
            # Move in a completely different direction
            turn_angle = random.uniform(120, 240)  # Turn significantly away from current direction
            await self.move_relative(turn_angle, 0)
            await asyncio.sleep(1)
            # Move forward more to get out of potential trap
            await self.move_relative(0, 10)
            await asyncio.sleep(1)
            # Recapture and replan
            await self.capture_image()
            await asyncio.sleep(1)
            await self.plan_path()
        
        # Continue following the new path
        await self.follow_path()
        
    async def capture_and_plan(self):
        """Capture an image and plan a path"""
        await self.capture_image()
        await asyncio.sleep(1)  # Wait for image to be processed
        await self.plan_path()
        await self.follow_path()
        
    async def emergency_stop(self):
        """Emergency stop if obstacle is too close"""
        await self.stop()
        print("Emergency stop triggered - obstacle too close!")
        # Back up a bit
        await asyncio.sleep(0.5)
        await self.move_relative(180, 2)  # Turn 180 degrees and move 2 units
        await asyncio.sleep(1)
    
    async def run(self, corner=None):
        """Run the navigation process"""
        # Connect to the WebSocket server
        await self.connect()
        
        # Start a task to listen for messages
        listener_task = asyncio.create_task(self.listen())
        
        # Reset the simulation
        await self.reset()
        await asyncio.sleep(1)
        
        # Set the goal
        await self.set_goal(corner=corner)
        await asyncio.sleep(1)
        
        print(f"Navigating to {corner if corner else 'NE'} corner")
        
        # Start navigation
        await self.capture_and_plan()
        
        # Wait until goal is reached or timeout
        timeout = 120  # seconds
        start_time = time.time()
        while not self.goal_reached and time.time() - start_time < timeout:
            await asyncio.sleep(1)
            
            # If not moving and not at goal, try to continue
            if not self.moving and not self.goal_reached:
                await self.capture_and_plan()
        
        if self.goal_reached:
            print(f"Navigation completed successfully! Collisions: {self.collision_count}")
        else:
            print(f"Navigation timed out after {timeout} seconds. Collisions: {self.collision_count}")
        
        # Cancel the listener task
        listener_task.cancel()
        try:
            await listener_task
        except asyncio.CancelledError:
            pass
        
        # Close the WebSocket connection
        await self.websocket.close()
        
        return self.collision_count

async def run_navigation_test(corners=["NE", "NW", "SE", "SW"], moving_obstacles=False, obstacle_speed=0.05):
    """Run navigation tests for multiple corners"""
    results = {}
    
    # Set up moving obstacles if requested
    if moving_obstacles:
        print(f"Setting up moving obstacles with speed {obstacle_speed}")
        payload = {
            "enabled": True,
            "speed": obstacle_speed,
            "bounds": {"minX": -45, "maxX": 45, "minZ": -45, "maxZ": 45},
            "bounce": True
        }
        response = requests.post(f"{API_URL}/obstacles/motion", json=payload)
        print(f"Moving obstacles response: {response.json()}")
    
    for corner in corners:
        print(f"\n=== Starting navigation to {corner} corner ===")
        navigator = RobotNavigator()
        collision_count = await navigator.run(corner=corner)
        results[corner] = collision_count
        print(f"=== Completed navigation to {corner} corner. Collisions: {collision_count} ===")
        # Wait a moment before the next test
        await asyncio.sleep(2)
    
    # Disable moving obstacles when done
    if moving_obstacles:
        payload = {"enabled": False}
        response = requests.post(f"{API_URL}/obstacles/motion", json=payload)
        print(f"Disabled moving obstacles: {response.json()}")
    
    print("\n=== Navigation Test Results ===")
    for corner, collisions in results.items():
        print(f"{corner} corner: {collisions} collisions")
    print(f"Average collisions: {sum(results.values()) / len(results)}")
    
    return results

async def run_obstacle_speed_test(speeds=[0.02, 0.05, 0.1, 0.15, 0.2]):
    """Run tests with different obstacle speeds and measure collision counts"""
    results = {}
    
    for speed in speeds:
        print(f"\n=== Testing with obstacle speed {speed} ===")
        test_results = await run_navigation_test(moving_obstacles=True, obstacle_speed=speed)
        avg_collisions = sum(test_results.values()) / len(test_results)
        results[speed] = avg_collisions
        print(f"=== Average collisions at speed {speed}: {avg_collisions} ===")
    
    print("\n=== Obstacle Speed Test Results ===")
    for speed, avg_collisions in results.items():
        print(f"Speed {speed}: {avg_collisions} average collisions")
    
    # Save results to file for visualization
    try:
        from visualize_results import save_results_to_file
        save_results_to_file(results)
        print("Results saved to level3_results.json")
        print("You can visualize the results by running: python visualize_results.py level3_results.json")
    except ImportError:
        print("Could not import visualize_results module. Results not saved to file.")
    
    return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Autonomous Robot Navigation')
    parser.add_argument('--mode', type=str, default='level1', 
                        choices=['level1', 'level2', 'level3', 'single'],
                        help='Test mode: level1 (static obstacles), level2 (moving obstacles), level3 (speed test), or single (single corner)')
    parser.add_argument('--corner', type=str, default='NE',
                        choices=['NE', 'NW', 'SE', 'SW'],
                        help='Corner to navigate to (for single mode)')
    parser.add_argument('--speed', type=float, default=0.05,
                        help='Obstacle speed (for level2 mode)')
    
    args = parser.parse_args()
    
    if args.mode == 'level1':
        print("Running Level 1 test: Static obstacles, all corners")
        asyncio.run(run_navigation_test())
    elif args.mode == 'level2':
        print(f"Running Level 2 test: Moving obstacles at speed {args.speed}, all corners")
        asyncio.run(run_navigation_test(moving_obstacles=True, obstacle_speed=args.speed))
    elif args.mode == 'level3':
        print("Running Level 3 test: Multiple speeds, all corners")
        asyncio.run(run_obstacle_speed_test())
    elif args.mode == 'single':
        print(f"Running single test to {args.corner} corner")
        navigator = RobotNavigator()
        asyncio.run(navigator.run(corner=args.corner))
    else:
        print("Invalid mode. Use --help for options.")
        
    print("Test completed!")