# ---------------------------- # ----------------------------
#   Personalized Final Consumption Tax, Regressivity, and Intergenerational Welfare
#   Simulation Code - Model Setup
#   Gabriel Marin, Anahuac University
#   This Julia script computes model primitives
# ---------------------------- # ----------------------------

# Create a structure first
struct Params
    beta_h::Float64
    beta_l::Float64
    alpha::Float64
    epsilon::Float64
    delta::Float64
    sigma::Float64
    share_ls::Float64
    A::Float64
    tau_s:: Float64
    cohorts::Int
    T:: Int
end

# Create model parameters
function create_params(; beta_h=0.94, beta_l = 0.94, alpha=0.35, epsilon=0.5598, delta = 0.075,
                        share_ls = 1.0, A=1.0, sigma =1.00, tau_s = 0.075, cohorts = 55, T=150)
    return Params(beta_h, beta_l, alpha, epsilon, delta, sigma, share_ls, A, tau_s, cohorts, T)
end

# Modify model parameters of interest
"""
Creates a new Params struct by taking a base struct and overriding
specified fields with keyword arguments.
"""
function create_params(base::Params; overrides...)
    # Get the fields from the base struct as a dictionary
    base_fields = Dict(f => getfield(base, f) for f in fieldnames(typeof(base)))
    
    # Merge the base fields with your overrides. The overrides will take precedence.
    all_fields = merge(base_fields, Dict(overrides))
    
    # Call the original create_params function with the complete set of fields
    return create_params(; all_fields...)
end
