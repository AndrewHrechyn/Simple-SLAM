import numpy as np
import matplotlib.pyplot as plt

def create_map():
    grid = np.zeros((100, 100))
    grid[30:70, 40] = 1
    grid[30:70, 60] = 1
    grid[30, 40:61] = 1
    grid[70, 40:61] = 1
    return grid

pose = np.array([50.0, 20.0])

def simulate_lidar(map_data, pose, num_rays=36, max_range=30):
    angles = np.linspace(0, 2 * np.pi, num_rays, endpoint=False)
    readings = []
    for angle in angles:
        for r in range(1, max_range):
            x = int(pose[0] + r * np.cos(angle))
            y = int(pose[1] + r * np.sin(angle))
            if 0 <= x < map_data.shape[0] and 0 <= y < map_data.shape[1]:
                if map_data[x, y] == 1:
                    readings.append((x, y))
                    break
        else:
            readings.append((int(pose[0] + max_range * np.cos(angle)),
                             int(pose[1] + max_range * np.sin(angle))))
    return readings


occupancy_grid = -np.ones((100, 100))

def update_map(grid, lidar_readings, pose):
    for x, y, in lidar_readings:
        num_steps = int(np.linalg.norm([x - pose[0], y - pose[1]]))

        for i in range(num_steps):
            xi = int(pose[0] + (x - pose[0]) * i / num_steps)
            yi = int(pose[1] + (y - pose[1]) * i / num_steps)

            if 0 <= xi < grid.shape[0] and 0 <= yi < grid.shape[1]:
                grid[xi, yi] = 0

        if  0 <= x < grid.shape[0] and 0 <= y < grid.shape[1]:
            grid[x, y] = 1


def display(grid, pose=None):
    plt.imshow(grid.T, origin='lower', cmap='gray', vmin=-1, vmax=1)

    if pose is not None:
        plt.scatter(pose[0], pose[1], color='red', marker='o', s=50)

    plt.grid(True)
    plt.show()


map_data = create_map()
lidar_date = simulate_lidar(map_data, pose)
update_map(occupancy_grid, lidar_date, pose)
display(occupancy_grid, pose)

