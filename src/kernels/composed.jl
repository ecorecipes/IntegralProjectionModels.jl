"""
Composed and mega-kernel types for combining sub-kernels.
"""

"""
    ComposedKernel{T<:Tuple}

Sum of sub-kernels: `K(z', z) = K₁(z', z) + K₂(z', z) + ...`.
Created by adding sub-kernels with `+`.
"""
struct ComposedKernel{T <: Tuple} <: AbstractIPMKernel
    subkernels::T
end

Base.:+(k1::AbstractSubKernel, k2::AbstractSubKernel) = ComposedKernel((k1, k2))
Base.:+(k1::ComposedKernel, k2::AbstractSubKernel) = ComposedKernel((k1.subkernels..., k2))
Base.:+(k1::AbstractSubKernel, k2::ComposedKernel) = ComposedKernel((k1, k2.subkernels...))
function Base.:+(k1::ComposedKernel, k2::ComposedKernel)
    return ComposedKernel((k1.subkernels..., k2.subkernels...))
end

"""
    MegaKernel{K,S}

Block-structured kernel for general (multi-state) models.
Maps `(state_from, state_to)` pairs to sub-kernels, with states
described by a collection of continuous and discrete domains.

# Fields
- `kernels`: Dict mapping `(Symbol, Symbol)` pairs to kernels
- `states`: NamedTuple of domains (ContinuousDomain or DiscreteDomain)
"""
struct MegaKernel{K, S}
    kernels::K
    states::S
end

function MegaKernel(; states, kernels...)
    kernel_dict = Dict{Tuple{Symbol, Symbol}, AbstractIPMKernel}()
    for (key, kern) in kernels
        # Parse key like :size_to_size or :seedbank_to_size
        parts = split(String(key), "_to_")
        length(parts) == 2 ||
            throw(ArgumentError("Kernel key must be in format :from_to_to, got :$key"))
        from = Symbol(parts[1])
        to = Symbol(parts[2])
        kernel_dict[(from, to)] = kern
    end
    return MegaKernel(kernel_dict, states)
end

# Extract the underlying state domain from a single sub-kernel or composed kernel.
_kernel_domain(k::PKernel) = k.domain
_kernel_domain(k::FKernel) = k.domain
_kernel_domain(k::CustomKernel) = k.domain
_kernel_domain(k::ComposedKernel) = _kernel_domain(first(k.subkernels))
function _kernel_domain(k)
    return throw(ArgumentError("cannot infer domain from kernel of type $(typeof(k))"))
end

"""
    ProductKernel(k1, k2, ...)
    ProductKernel(kernels::Tuple, domain::ProductDomain)

Separable (Kronecker) multi-dimensional IPM kernel representing independent
transitions along each axis of a `ProductDomain`:

```math
K((x', y'), (x, y)) = K_1(x', x) \\cdot K_2(y', y)
```

Materialises in column-major order (first axis fastest) as
`kron(materialize(k2), materialize(k1))` in 2D, and inductively
`foldl((acc, M) -> kron(M, acc), mats)` in general dimensions.
"""
struct ProductKernel{K <: Tuple{Vararg{AbstractIPMKernel}}, D <: ProductDomain} <:
    AbstractSubKernel
    kernels::K
    domain::D

    function ProductKernel(
            kernels::K,
            domain::D
        ) where {
            K <: Tuple{Vararg{AbstractIPMKernel}},
            D <: ProductDomain,
        }
        length(kernels) == ndims(domain) ||
            throw(DimensionMismatch("number of factor kernels ($(length(kernels))) must match ndims(domain) ($(ndims(domain)))"))
        return new{K, D}(kernels, domain)
    end
end

function ProductKernel(k1::AbstractIPMKernel, ks::AbstractIPMKernel...)
    all_ks = (k1, ks...)
    doms = map(_kernel_domain, all_ks)
    return ProductKernel(all_ks, ProductDomain(doms))
end
