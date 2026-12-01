"""
Categorical composition tools for Integral Projection Models.

General-purpose kernel/matrix operators inspired by applied category theory:

- **`left_kan_extension`**: kernel density → matrix (midpoint discretisation / projection)
- **`right_kan_extension`**: matrix → piecewise-constant kernel density (bin-wise embedding)
- **`stratify`**: local matrix + coupling → block-structured spatial matrix
- **`coarsen`**: fine matrix → coarse matrix via equal-bin aggregation
- **`compose_kernels`**: sum sub-kernels additively on a shared domain (without Catlab)

`left_kan_extension`, `right_kan_extension`, `stratify`, `coarsen` and `compose_from_uwd`
are defined in StructuredPopulationCore.jl, for the domain and matrix types shared by the
stack, and re-exported from here. They are the same functions that
CategoricalPopulationDynamics.jl extends, so the names can be used unqualified with both
packages loaded. `compose_kernels` is defined below.

None of these needs Catlab.jl; the Catlab extension (`IntegralProjectionModelsCatlabExt`)
adds `compose_from_uwd` on `ContinuousDomain` (for general `FinFunction` coarsening and
true UWD-wired composition, use `CategoricalPopulationDynamics.jl`).
"""

"""
    compose_kernels(sub_kernels, domain::ContinuousDomain)

Compose sub-kernel functions additively and discretise onto the given domain.

This is the concrete evaluation of an **undirected wiring diagram** (UWD)
without requiring Catlab: each sub-kernel shares the same trait axes, and
the composition rule sums their contributions.

``K_{ij} = \\sum_k h \\cdot K_k(z_i, z_j)``

# Arguments
- `sub_kernels`: a `NamedTuple`, `Dict`, or iterable of `(name, fn)` pairs
  where each `fn` is a callable `(z_new, z) -> Real`
- `domain`: a `ContinuousDomain`

# Returns
- `K::Matrix{Float64}`: the summed, discretised transition matrix

See also: `compose_from_uwd` (from `StructuredPopulationCore`) for the form that takes a Catlab wiring diagram.
"""
function compose_kernels(sub_kernels, domain::ContinuousDomain)
    z = meshpoints(domain)
    h = step_size(domain)
    m = length(z)
    K = zeros(m, m)
    for (_, kfn) in pairs(sub_kernels)
        for j in 1:m
            for i in 1:m
                K[i, j] += h * kfn(z[i], z[j])
            end
        end
    end
    return K
end
