# ---------------------------- # ----------------------------
#   Personalized Final Consumption Tax, Regressivity, and Intergenerational Welfare
#   Simulation Code - Household Problem
#   Gabriel Marin, Anahuac University
#   This Julia script computes the household optimization problem
#   and solves for consumption, savings, and transfers
# ---------------------------- # ----------------------------

# We need to create a function that will solve for the transfer s.t it meets and average tax rate target
function solve_transfer_for_avg_tax(
    lifetime_consumption::Vector{Float64},
    tau_s::Float64,
    avg_tau_target::Float64;
    alpha_rein::Float64 = 0.0
)
    total_consumption = sum(lifetime_consumption)
    
    # From the average tax rate formula:
    # τ_avg = [τ^s × C - α × C - T] / C
    # Solving for T:
    T = (tau_s - alpha_rein - avg_tau_target)*total_consumption 
    return T
end

function solve_transfers_by_cohort(
    consumption_matrix::Matrix{Float64},
    household_type::Symbol,
    tau_s::Float64,
    avg_tau_target::Float64;
    alpha_rein::Float64 = 0.0
)
    n_cohorts = size(consumption_matrix, 1)
    transfers = zeros(n_cohorts)
    
    for cohort in 1:n_cohorts
        # Extract remaining lifetime consumption for this cohort
        # Cohort 1: ages 1 to 55
        # Cohort 2: ages 2 to 55
        # Cohort 53: ages 53 to 55
        remaining_life = consumption_matrix[cohort, cohort:end]
        
        transfers[cohort] = solve_transfer_for_avg_tax(
            remaining_life,
            tau_s,
            avg_tau_target;
            alpha_rein = alpha_rein
        )
    end
    
    return transfers
end

# Household problem
# We will use a shooting algorithm to solve for consumption and savings of each cohort
# given tau, capital and factor prices, each cohort solves Euler Equation and budget constraint per period 
# since all consumption is a function of C0, guess C0 and then solve using a nonlinear solver, we know
# the terminal condition -> S(55) = 0, old cohort will consume all of its income.

# First create endowment function
# ---------------------------------------------
# Child endowment vectors from wage paths
# e_H[t] = phi_w * w_H[t],   e_L[t] = phi_l * w_L[t]
# Defaults: phi_w = phi_l = 0.5
# ---------------------------------------------
function child_endowments(wH::AbstractVector{<:Real}, wL::AbstractVector{<:Real};
                          phi_h::Float64 = 1.50, phi_l::Float64 = 1.50)
    T = length(wH)
    @assert length(wL) == T "wH and wL must have the same length"
    eH = similar(wH, Float64)
    eL = similar(wL, Float64)
    @inbounds for t in 1:T
        eH[t] = phi_h * float(wH[t])
        eL[t] = phi_l * float(wL[t])
    end
    return eH, eL
end

# Use the global constant definition (outside the function)
HUGE_PENALTY = 1.0e10 

function solve_cohort_lifetime_robust(
    starting_age::Int,
    initial_savings::Float64,
    endowment_young::Float64,
    endowment_pay_per_adult::Union{Float64, Vector{Float64}},
    transfers::Vector{Float64},
    wages::Vector{Float64},
    r::Vector{Float64},
    tau::Vector{Float64},
    beta::Float64,
    p::Params;
    min_consumption::Float64 = 0.01,
    min_savings::Float64 = -0.001 # Strict non-negativity
)
    S = p.cohorts
    remaining_periods = S - starting_age + 1
    
    # --- Direct solution for the final-period cohort ---
    if remaining_periods == 1
        # This cohort is in its last period of life. Their problem is static.
        c = zeros(1)
        s = zeros(1)

        # Total resources are initial assets (plus interest) and any final transfers.
        # Note: transfers[1] is the transfer for the first (and only) remaining period.
        total_resources = (1.0 + r[1]) * initial_savings + transfers[1]

        if total_resources > 0
            # Optimal choice is to consume all resources.
            # (1 + τ)c = resources  =>  c = resources / (1 + τ)
            c[1] = total_resources / (1.0 + tau[1])
            s[1] = 0.0 # Terminal savings are zero by definition.
            
            # Final check: is consumption non-negative?
            if c[1] < min_consumption
                @warn "Final period cohort (age $starting_age) has insufficient resources for minimum consumption. Check parameters."
                c[1] = min_consumption
                # Recalculate savings to be consistent, which will be negative. This signals failure.
                s[1] = total_resources - (1.0 + tau[1]) * c[1]
                return c, s, false
            end

            return c, s, true
        else
            # Insolvency: Their savings + transfers are not enough to have positive consumption.
            @warn "Final period cohort (age $starting_age) is insolvent. total_resources <= 0."
            c[1] = min_consumption
            s[1] = -HUGE_PENALTY # Signal catastrophic failure.
            return c, s, false
        end
    end
    # --- End of Modification ---

    # The rest of the function for younger cohorts (remaining_periods > 1) is unchanged.
    total_lifetime_resources = initial_savings + sum(wages) + sum(transfers) + endowment_young
    
    function get_lifecycle_paths(c1::Float64)
        c = zeros(remaining_periods)
        s = zeros(remaining_periods)
        c[1] = max(c1, min_consumption)
        
        if c[1] * (1.0 + tau[1]) > total_lifetime_resources 
             s[end] = -HUGE_PENALTY
             return c, s
        end

        for j in 1:remaining_periods
            age = starting_age + j - 1
            savings_carried = (j == 1) ? initial_savings : s[j-1]

            lump_sum_transfer = p.share_ls * transfers[j]
            forced_savings_transfer = (1.0 - p.share_ls) * transfers[j]
            
            income = (age == 1) ? endowment_young + lump_sum_transfer :
                     (2 <= age <= S - 1) ? wages[j] + lump_sum_transfer - (isa(endowment_pay_per_adult, Vector) ? endowment_pay_per_adult[j] : endowment_pay_per_adult) :
                     lump_sum_transfer

            s[j] = (1.0 + r[j]) * (savings_carried) + income - (1.0 + tau[j]) * c[j] + forced_savings_transfer
            
            if j < remaining_periods
                c_next = ((beta * (1.0 + r[j+1]) * (1.0 + tau[j]) / (1.0 + tau[j+1]))^(1/p.sigma)) * c[j]
                c_next = clamp(c_next, min_consumption, total_lifetime_resources * 5.0) 
                c[j+1] = max(c_next, min_consumption)
            end
        end
        return c, s
    end
    
    objective_func(c1) = get_lifecycle_paths(c1)[2][end]

    low_c = min_consumption
    high_c = total_lifetime_resources
    
    s_at_high = objective_func(high_c)
    if s_at_high > 0
        for _ in 1:30 
            high_c *= 1.5 
            s_at_high = objective_func(high_c)
            if s_at_high < 0 || s_at_high == HUGE_PENALTY; break; end
        end
        if s_at_high > 0
            @warn "Bisection failed to find a negative bound for initial consumption."
            return zeros(remaining_periods), zeros(remaining_periods), false
        end
    end
    
    s_at_low = objective_func(low_c)
    if s_at_low <= 0 
       @warn "Minimum consumption yields non-positive terminal savings. Check parameters/transfers."
       return zeros(remaining_periods), zeros(remaining_periods), false
    end

    tol = 1e-12
    c1_sol = 0.0
    for i in 1:1000
        c1_sol = (low_c + high_c) / 2
        s_terminal = objective_func(c1_sol)
        if abs(s_terminal) < tol || abs(high_c - low_c) < tol; break; end
        if s_terminal == HUGE_PENALTY
             high_c = c1_sol
        elseif s_terminal > 0 
             low_c = c1_sol
        else 
             high_c = c1_sol
        end
    end

    final_c, final_s = get_lifecycle_paths(c1_sol)
    
    if sum(final_c) >= 1e-9
        return final_c, final_s, true
    else
        @warn "Unconstrained solution resulted in C ≈ 0. Check parameters."
        return zeros(remaining_periods), zeros(remaining_periods), false
    end
end

"""
Calculates total lifetime utility for a given consumption path, beta, and sigma (CRRA parameter).
Handles the special case sigma=1 (log utility).
"""
function calculate_lifetime_utility(c_path::Vector{Float64}, beta::Float64, sigma::Float64)
    utility = 0.0
    # Add a small tolerance check for sigma ≈ 1 to handle potential floating point inaccuracies
    log_case_tolerance = 1e-9 

    for (j, c) in enumerate(c_path)
        if c <= 0
            # Return a very large negative number if consumption is ever non-positive
            return -1.0e12
        end

        period_utility = 0.0
        if abs(sigma - 1.0) < log_case_tolerance # Check if sigma is approximately 1
            period_utility = log(c) # Log utility case
        else
            period_utility = (c^(1.0 - sigma)) / (1.0 - sigma) # CRRA utility case
        end
        
        utility += beta^(j-1) * period_utility
    end
    return utility
end