# Purpose of this non-module format is just to package all the dependencies into one command
# Reason for each is given above the include statement

# Basic differential equation functionality
using OrdinaryDiffEq

# Optimization toolboxes
using Optimization, OptimizationOptimisers, SciMLSensitivity

# Needed to create continuous functions from observed data
using DataInterpolations

# Deep learning libraries and supporting infrastructure
using Lux, ComponentArrays

# Basic statistics and randomization libraries
using StatsBase, StableRNGs, Random

# Tools for SINDy and Symbolic Regression fits
using ModelingToolkit, DataDrivenDiffEq, DataDrivenSparse

# Graphics libraries
#using Plots, CairoMakie, GLMakie

using DataFrames, CSV, MAT, Serialization, Peaks