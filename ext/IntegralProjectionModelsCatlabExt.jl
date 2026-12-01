module IntegralProjectionModelsCatlabExt

using IntegralProjectionModels
using Catlab
using Catlab.WiringDiagrams      # UWD boxes / junctions

# Note: `FinFunction`-based `coarsen(::AbstractMatrix, ::FinFunction; weights=nothing)`
# is provided by CategoricalPopulationDynamics.jl; this extension intentionally does NOT
# define a `coarsen(::Matrix, ::FinFunction)` method so it cannot hijack
# CategoricalPopulationDynamics's measure-weighted functorial `coarsen` when both packages
# are loaded together. Equal-bin `coarsen(A, from::ContinuousDomain, to::ContinuousDomain)`
# is inherited directly from StructuredPopulationCore.

"""
    compose_from_uwd(uwd, sub_kernels::Dict, domain::ContinuousDomain)

Discretise and additively sum box kernels onto a **single shared `ContinuousDomain`**.

Each box in `uwd` is looked up by name in `sub_kernels`, discretised with the midpoint
rule on `domain`, and summed into one `m × m` transition matrix.

!!! note "Junction wiring is ignored"
    `compose_from_uwd` does **not** use the UWD's junction wiring to merge or separate
    distinct state variables — it treats all boxes as additive contributions on the single
    shared `domain`. When `uwd` has more than one junction, a warning is emitted. For true
    UWD-wired composition across distinct junctions, use `oapply` on `ProjectionSharer`s
    or `compose` on `OpenCommunity`s in `CategoricalPopulationDynamics.jl`.

# Example
```julia
using Catlab.Programs: @relation
uwd = @relation (z,) begin
    survive_grow(z)
    reproduce(z)
end

sub_kernels = Dict(
    :survive_grow => (z_new, z) -> s(z) * g(z_new, z),
    :reproduce    => (z_new, z) -> f(z) * r(z_new),
)

K = compose_from_uwd(uwd, sub_kernels, domain)
```
"""
function IntegralProjectionModels.compose_from_uwd(uwd, sub_kernels::Dict,
                                                   domain::IntegralProjectionModels.ContinuousDomain)
    n_junctions = nparts(uwd, :Junction)
    if n_junctions > 1
        @warn "compose_from_uwd ignores UWD junction wiring ($n_junctions junctions) and " *
              "sums all box kernels onto the single shared domain. Use `oapply` on " *
              "`ProjectionSharer`s or `compose` on `OpenCommunity`s in " *
              "`CategoricalPopulationDynamics.jl` for UWD-wired composition."
    end

    z = IntegralProjectionModels.meshpoints(domain)
    h = IntegralProjectionModels.step_size(domain)
    m = length(z)
    K = zeros(m, m)

    n_boxes = nparts(uwd, :Box)
    for b in 1:n_boxes
        box_name = Symbol(subpart(uwd, b, :name))
        haskey(sub_kernels, box_name) ||
            error("No sub-kernel provided for UWD box :$box_name. " *
                  "Available: $(collect(keys(sub_kernels)))")
        kfn = sub_kernels[box_name]
        @inbounds for j in 1:m
            for i in 1:m
                K[i, j] += h * kfn(z[i], z[j])
            end
        end
    end
    return K
end

end # module
