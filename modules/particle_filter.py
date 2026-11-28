import numpy as np
from spatialmath import SE2

class ParticleSystem:
    """Class to efficiently manage all particles using vectorized operations"""

    def __init__(self, num_particles):
        """
        Initialize particle system with vectorized storage

        Args:
            num_particles: Number of particles to maintain
        """
        # Store poses as a single NumPy array [x, y, theta] for each particle
        self.poses = np.zeros((num_particles, 3))
        self.weights = np.ones(num_particles) / num_particles
        self.errors = np.zeros(num_particles)

    def get_particle(self, index):
        """Get particle data as a tuple (pose, weight, map)"""
        return self.poses[index], self.weights[index]

    def set_particle(self, index, pose, weight):
        """Set particle data"""
        self.poses[index] = pose
        self.weights[index] = weight

    def copy_particle(self, source_idx, target_idx):
        """Copy a particle from source to target index"""
        self.poses[target_idx] = self.poses[source_idx].copy()
        self.weights[target_idx] = self.weights[source_idx]

    def __getitem__(self, idx):
        return self.get_particle(idx)

class ParticleFilter:
    def __init__(self, nparts, cov=np.eye(3)):
        """
        A particle filter for 2D localization.
        :param nparts: The number of particles to initially maintain
        :param cov: The covariance to use to generate new particle predictions.
        """
        self.particles = ParticleSystem(nparts)
        self.cov = cov
        self.likelihood_field = np.zeros((800, 800))

    def predict(self, odom_delta):
        """
        Predict new poses for particles based on odometry delta (IN WORLD FRAME)
        :param odom_delta: array containing the measured change in pose by odometry
        :return: None. Particles are updated in-place
        """
        new_poses = np.random.multivariate_normal(odom_delta, self.cov)
        self.particles.poses += new_poses


    def update(self, scan):
        for i, particle in enumerate(self.particles.poses):
            nscan = (SE2(particle)*scan.T).T
            weight = self.match(nscan)
            self.particles.weights[i] = weight
        exps = np.exp(self.particles.weights)
        self.particles.weights = exps / np.sum(exps)  # softmax

    def match(self, scan):
        # Transform from world frame to image frame
        indexable = self.transform_to_img_frame(scan)
        return self.likelihood_field[indexable[:, 0], indexable[:, 1]]

    def transform_to_img_frame(self, scan):
        # Make sure to handle ints and oob
        return scan