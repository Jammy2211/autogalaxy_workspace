The `primary_beam` folder contains an example script showing how to include the primary beam of the antennas in a fit to
`Interferometer` data.

The primary beam is the sensitivity of each antenna as a function of direction. Without it, the inferred galaxy is too
faint, in particular at high frequencies and for galaxies which are not at the pointing centre.

# Files

- `start_here`: Simulate visibilities with a Gaussian primary beam, fit them with and without the beam, and load a beam
  from a .fits file.

# Results

These scripts only give a brief overview of how to analyse and interpret the results of a galaxy model fit.

A full guide to result analysis is given at `autogalaxy_workspace/*/guides/results`.
