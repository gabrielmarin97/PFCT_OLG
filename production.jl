# ---------------------------- # ----------------------------
#   Personalized Final Consumption Tax, Regressivity, and Intergenerational Welfare
#   Simulation Code - Production
#   Gabriel Marin, Anahuac University
#   This Julia script computes required functions from production side
#   including factor prices
# ---------------------------- # ----------------------------

# ----------------------------
#    Y(t) = A * K(t)^alpha * N(t)^(1 - alpha)
#    N(t) = H(t)^epsilon * L(t)^(1 - epsilon)
#    Wages: w_H = Y_N * N_H,  w_L = Y_N * N_L
#    Interest: r(t) = dY/dK
# ----------------------------

# Effective labor 
function eff_labor(H::Real, L::Real, p::Params)
    return H^(p.epsilon) * L^(1.0 - p.epsilon)
end

# --- production: scalar K method ---
function production(K::Real, H::Real, L::Real, p::Params)
    N = eff_labor(H, L, p)
    Y = p.A * (K^p.alpha) * (N^(1.0 - p.alpha))
    return float(Y), float(N)   # return Float64 for consistency
end

# --- production: vector K method (keeps previous vectorized behaviour) ---
function production(K::AbstractVector{<:Real}, H::Real, L::Real, p::Params)
    N = eff_labor(H, L, p)
    # elementwise power on K vector
    Y = p.A .* (K .^ p.alpha) .* (N^(1.0 - p.alpha))
    return Array{Float64}(Y), float(N)
end

# Marginal product of labor aggregate N (works for scalar K)
function dY_dN(K::Real, H::Real, L::Real, p::Params)
    Y, N = production(K, H, L, p)
    return (1.0 - p.alpha) * Y / N
end

# If you ever call dY_dN on a vector of K, use broadcasting from caller:
# e.g., dY_dN.(K_vec, Ref(H), Ref(L), Ref(p))

# Marginal contributions inside N (unchanged but typed to Real)
function dN_dH(H::Real, L::Real, p::Params)
    N = eff_labor(H, L, p)
    return p.epsilon * N / H
end

function dN_dL(H::Real, L::Real, p::Params)
    N = eff_labor(H, L, p)
    return (1.0 - p.epsilon) * N / L
end

# Wages: w_H = Y_N * N_H, w_L = Y_N * N_L
function wages(K::Real, H::Real, L::Real, p::Params)
    YN = dY_dN(K, H, L, p)
    NH = dN_dH(H, L, p)
    NL = dN_dL(H, L, p)
    w_H = YN * NH
    w_L = YN * NL
    return float(w_H), float(w_L)
end

# Interest rate (gross marginal product of capital) — handle K==0 defensively
function ret(K::Real, H::Real, L::Real, p::Params)
    # avoid division by zero; return large number or NaN as appropriate
    if K == 0
        @warn "ret called with K == 0; returning NaN to avoid division by zero"
        return NaN
    end
    Y, _ = production(K, H, L, p)
    return float(p.alpha * Y / K)
end

"""
    implied_K(mpk::Real, H::Real, L::Real, p::Params)

Calculates the capital stock K implied by a given marginal product of capital (mpk).

This function inverts the relationship `mpk = alpha * Y / K`.
"""
function implied_K(mpk::Real, H::Real, L::Real, p::Params)
    # 1. Calculate effective labor N, same as in your production function
    N = eff_labor(H, L, p)
    
    # 2. Use the inverted formula to solve for K
    term1 = (p.alpha * p.A * (N^(1.0 - p.alpha))) / mpk
    K = term1^(1.0 / (1.0 - p.alpha))
    
    return float(K)
end

# Wage gap is important, solve for corresponding wage ratio.

"""
    solve_for_epsilon(target_ratio::Real, H::Real, L::Real)

Calculates the value of the parameter epsilon required to match a target
wage ratio (w_H / w_L) given the total supplies of high-skilled (H) and
low-skilled (L) labor.
"""
function solve_for_epsilon(target_ratio::Real, H::Real, L::Real)
    # Let R be the target_ratio. The formula is derived from:
    # R = (epsilon / (1 - epsilon)) * (L / H)
    
    # Isolate the epsilon term
    term = target_ratio * (H / L)
    
    # Solve for epsilon
    epsilon = term / (1.0 + term)
    
    return float(epsilon)
end