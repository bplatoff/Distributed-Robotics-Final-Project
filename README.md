# Capability-Based Coverage Control for Heterogeneous Multi-Robot Teams

MEAM 6240 (Distributed Robotics) final project, University of Pennsylvania, Fall 2026.

## Focus

Robot teams often mix sensor payloads, and each sensing capability is needed in different parts of the environment. This project measures coverage **per capability** and asks:

When robots share capabilities, does coverage improve or degrade, and how does that depend on how much the capabilities' importance densities overlap?

A robot carrying two sensors can only be in one place. It should serve both capabilities well when the densities overlap and poorly when they are far apart.

## Approach

- **Model:** a known 2D environment, two capabilities (A and B), each with its own density, and three robot types: A-only, B-only, and AB.
- **Controller:** each capability has its own Voronoi partition among the robots that carry it, following Cortés et al. (2004) and Santos et al. (2018). Robots follow the gradient of the summed per-capability coverage cost, so an AB robot is pulled toward both of its cell centroids.
- **Overlap measure:** the Bhattacharyya coefficient, BC = Σ √(φ_A φ_B) over the grid. BC = 0 means the densities share no area and BC = 1 means they are identical.

## Experiments

- **Capability sharing:** vary the number of AB robots with a fixed sensor budget and with a fixed robot count.
- **Density overlap:** repeat each team at BC ≈ 0, 0.25, 0.5, 0.75, and 1.
- **Nested classes:** teams with only A-only and AB robots, to find which capability is covered worse.
- **Baseline:** each AB robot assigned to a single capability, to show what joint optimization gains.

The main metric is the **coupling penalty**: per-capability cost divided by the cost of a homogeneous team with the same number of sensors. A value of 1 means sharing cost nothing.

## Implementation

Python, NumPy, and Matplotlib on a 100 x 100 grid. Each condition runs 10 times from a common home base.
