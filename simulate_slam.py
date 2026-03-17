import numpy as np
import matplotlib.pyplot as plt


def create_map():
    grid = np.zeros((100, 100))
    grid[30:70, 40] = 1
    grid[30:70, 60] = 1
    grid[30, 40:61] = 1
    grid[70, 40:61] = 1
    return grid


def simulate_lidar(map_data, pose, num_rays=72, max_range=40):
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


def update_map(grid, lidar_readings, pose):
    for x, y in lidar_readings:
        dist = np.linalg.norm([x - pose[0], y - pose[1]])
        num_steps = int(dist)

        for i in range(num_steps):
            xi = int(pose[0] + (x - pose[0]) * i / num_steps)
            yi = int(pose[1] + (y - pose[1]) * i / num_steps)
            if 0 <= xi < grid.shape[0] and 0 <= yi < grid.shape[1]:
                grid[xi, yi] = 0

        if dist < 39 and 0 <= x < grid.shape[0] and 0 <= y < grid.shape[1]:
            grid[x, y] = 1


map_data = create_map()
occupancy_grid = -np.ones((100, 100))
pose = np.array([50.0, 20.0])

plt.figure(figsize=(8, 8))

for t in range(200):
    angle = t * 0.15
    pose[0] = 50 + 35 * np.cos(angle)
    pose[1] = 50 + 35 * np.sin(angle)

    lidar_data = simulate_lidar(map_data, pose)

    update_map(occupancy_grid, lidar_data, pose)

    plt.clf()
    plt.imshow(occupancy_grid.T, origin='lower', cmap='gray', vmin=-1, vmax=1)
    plt.scatter(pose[0], pose[1], color='red', marker='o', s=50, label='Robot')

    for rx, ry in lidar_data:
        plt.plot([pose[0], rx], [pose[1], ry], color='yellow', alpha=0.1, linewidth=0.5)

    plt.title(f"SLAM Simulation - Step {t}")
    plt.pause(0.05)

plt.show()