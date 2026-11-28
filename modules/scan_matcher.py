"""
Scan Matching with PLICP - Real Data Processing

This module handles real-time scan matching using the PLICP algorithm
for mobile robot localization and mapping.
"""

import numpy as np
from .icp import ICP
from .utilities import downsample_scan, VoxelMap
from collections import deque
from spatialmath import SE2


# ============================================================================
# Scan Matcher
# ============================================================================

class SE2ScanMatcher:
    """
    Manages scan-to-map and scan-to-scan matching, representing pose as SE2.

    Maintains both a local buffer of recent scans and a global map.
    """

    def __init__(self, global_voxel_size=0.05, **kwargs):
        self.prev_scan = None
        self.global_map = VoxelMap(global_voxel_size)
        self.pose = SE2()
        self.pose_history = SE2()
        self.icp_args = kwargs

    def add_ackerman(self, rpm, steer, dt,
                     L=0.324, kRPM=(np.pi * 0.05 / (60 * 11.838)), kSteer=22/45):
        v = kRPM * rpm
        # In the local frame, 'v' is entirely in the robot's local x-axis
        local_dx = v * dt
        local_dy = 0.0
        local_dtheta = (v / L * np.tan(np.deg2rad(steer * kSteer))) * dt

        delta_T = SE2(local_dx, local_dy, local_dtheta)
        self.pose *= delta_T
        return delta_T

    def add_scan(self, points, voxel_map_radius=0, downsample_vsize=0):
        """
        Add a new scan and update map.

        Args:
            points: (N, 2) new scan in sensor frame
            voxel_map_radius: Radius to extract nearby points from voxel map. If 0, scan-scan matching is used
            downsample_vsize: Voxel size to use to downsample the input point cloud. If 0, the full cloud is used.

        Returns:
            pose_update: [dx, dy, dtheta] correction from scan matching
        """
        # For first scan, just add to map
        if self.prev_scan is None:
            points_world = downsample_scan(points, voxel_size=0.05)
            self.prev_scan = points_world.copy()
            # self.scan_window.append(points_world)
            self.global_map.add_points(points_world)
            self.pose_history.append(self.pose.copy())
            return SE2(), np.eye(3)

        # Transform to world frame
        if downsample_vsize > 0:
            points = downsample_scan(points, downsample_vsize)

        if voxel_map_radius > 0:
            # --- NEW: get local map instead of previous scan ---
            target = self.global_map.get_local_map(self.pose.t, voxel_map_radius)

            if len(target) < 100:
                target = self.prev_scan
        else:
            # Match to previous scan
            target = self.prev_scan

        # Transform previous scan to current sensor frame
        pose_inv = self.pose.inv()
        target_local = (pose_inv*target.T).T

        # Run ICP
        T, cov = ICP(
            points, target_local,
            **self.icp_args
        )
        T = SE2(T.tolist())
        self.pose *= T
        self.pose_history.append(self.pose.copy())

        # Update representations
        points_world = (self.pose*points.T).T
        self.prev_scan = points_world.copy()
        # self.scan_window.append(points_world)
        self.global_map.add_points(points_world)

        return T, cov  # The shift, not the absolute pose. Nice!

    def get_map(self):
        """Get current global map."""
        return self.global_map.get_points()

    def get_pose(self):
        """Get current pose estimate."""
        return self.pose.copy()

    def get_trajectory(self):
        """Get full pose history as [x, y, theta]."""
        return np.array(self.pose_history.xyt())

    def reset(self):
        """Reset matcher."""
        # self.scan_buffer.clear()
        self.global_map.clear()
        self.pose = SE2()
        self.pose_history.clear()

# ============================================================================

if __name__ == "__main__":
    # Demonstrate the scan matcher
    print("Scan Matching Demo")
    print("=" * 60)
    
    # Create matcher
    matcher = SE2ScanMatcher(global_voxel_size=0.05)
    
    # Generate fake scans
    np.random.seed(42)
    
    for i in range(10):
        # Simulate scan from robot moving in circle
        angle = 2 * np.pi * i / 10
        radius = 2.0
        true_x = radius * np.cos(angle)
        true_y = radius * np.sin(angle)
        true_theta = angle
        
        # Generate scan (points on a wall)
        x_wall = np.linspace(0, 1, 50)
        y_wall = np.ones(50) * 0.5
        scan = np.stack([x_wall, y_wall], axis=1)
        
        # Add some noise
        scan += np.random.normal(0, 0.01, scan.shape)
        
        # Process scan
        pose_update = matcher.add_scan(scan)
        pose = matcher.get_pose().xyt()
        
        print(f"Scan {i:2d}: pose=[{pose[0]:6.3f}, {pose[1]:6.3f}, "
              f"{np.degrees(pose[2]):7.2f}°], "
              f"update=[{pose_update[0]:6.3f}, {pose_update[1]:6.3f}, "
              f"{np.degrees(pose_update[2]):6.2f}°]")
    
    # Print final map size
    print(f"\nFinal map: {matcher.global_map.size()} voxels, "
          f"{len(matcher.get_map())} points")
