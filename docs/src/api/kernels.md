# Kernels

Kernels are the core of an IPM, encoding how individuals transition between states over
one time step. This page covers kernel types, eviction correction, subkernels, and
kernel composition.

## Abstract Types

```@docs
AbstractIPMKernel
AbstractSubKernel
```

## Kernel Families

Kernel families classify transitions between continuous (C) and discrete (D) state
variables (`CC`, `CD`, `DC`, `DD`).

```@docs
KernelFamily
```

## Eviction Correction

Eviction correction prevents loss of individuals outside domain boundaries due to
truncated distributions (`NoCorrection`, `TruncatedDistributions`, `DiscreteExtrema`).

```@docs
EvictionCorrection
truncated_growth
truncated_recruit
apply_discrete_extrema!
```

## Subkernels

Subkernels represent individual demographic processes (survival/growth, fecundity, etc.).

```@docs
PKernel
FKernel
CustomKernel
MatrixKernel
```

## Composed, Product, and Periodic Kernels

Composed kernels combine subkernels into a full projection kernel; `ProductKernel` builds
separable multi-dimensional kernels via Kronecker products; `PeriodicIPM` represents
seasonal cycles of kernels (`period` returns the cycle length).

```@docs
ComposedKernel
MegaKernel
ProductKernel
PeriodicIPM
DiscretizedKernel
materialize
periodic_monodromy
```
