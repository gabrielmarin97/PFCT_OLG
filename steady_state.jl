# ---------------------------- # ----------------------------
#   Personalized Final Consumption Tax, Regressivity, and Intergenerational Welfare
#   Simulation Code - Steady-State
#   Gabriel Marin, Anahuac University
#   This Julia script computes the steady-state simulations
# ---------------------------- # ----------------------------


"""
    solve_steady_state_(p; k_initial, ...)

Solves for the steady-state using a Gauss-Seidel iterative approach.
"""

function solve_steady_state(
    p::Params;
    k_initial::Float64,
    tau_s::Float64,
    alpha_rein_h::Float64,
    alpha_rein_l::Float64,
    avg_tau_target_h::Float64,
    avg_tau_target_l::Float64,
    omega::Float64 = 1.0, # Dampening parameter for capital update
    tol::Float64 = 1e-7,
    tol_mc:: Float64 = 1e-4,
    max_iter::Int = 1000
)
    println("--- Solving for Steady State via Gauss-Seidel ---")
    
    S = p.cohorts
    n_adults = S - 2


    H_total = share_high * n_adults
    L_total = share_low * n_adults

    pop_size_h = share_high 
    pop_size_l = share_low 
    
    # --- 1. Initialization ---
    K = k_initial
    transfers_h = zeros(S)
    transfers_l = zeros(S)
    tau_ss_vec = fill(tau_s, S)

    c_path_h, s_path_h = zeros(S), zeros(S)
    c_path_l, s_path_l = zeros(S), zeros(S)
    error_MC = NaN

    println("\n--- INITIAL STATE DIAGNOSTIC ---")
    println("Initial K Guess: ", k_initial)
    # Calculate prices for the initial guess
    w_h_init, w_l_init = wages(k_initial, H_total, L_total, p)
    mpk_init = ret(k_initial, H_total, L_total, p)
    r_init = mpk_init - p.delta
    println("Initial w_h: ", w_h_init)
    println("Initial r:   ", r_init)
    println("--------------------------------\n")

    # Initialize a vector to store the history of K
    k_path = [k_initial]

    for i in 1:max_iter
        # --- Update Factor Prices ---
        w_h_ss, w_l_ss = wages(K, H_total, L_total, p)
        mpk_ss = ret(K, H_total, L_total, p) # Get the gross return
        r_ss = mpk_ss - p.delta   # Calculate the net return for households
    
        
        w_h_vec = fill(w_h_ss, S); w_l_vec = fill(w_l_ss, S); r_vec = fill(r_ss, S)
        e_h, e_l = child_endowments(w_h_vec, w_l_vec)
        e_h_adult = e_h[1] / n_adults
        e_l_adult = e_l[1] / n_adults


        # --- Constants for failure handling ---
        MIN_PATH_VALUE = 1e-8
    
    # ---  Solve Household Problem (robust calls) ---
        c_path_h, s_path_h, success_h = solve_cohort_lifetime_robust(1, 0.00, e_h[1], e_h_adult, transfers_h, w_h_vec, r_vec, tau_ss_vec, p.beta_h, p)
        c_path_l, s_path_l, success_l = solve_cohort_lifetime_robust(1, 0.00, e_l[1], e_l_adult, transfers_l, w_l_vec, r_vec, tau_ss_vec, p.beta_l, p)
        
        # --- Handle Failures (CRITICAL NAN FIX) ---
        if !success_h
            @warn "High-type solver failed, substituting minimal paths."
            c_path_h = fill(MIN_PATH_VALUE, S)
            s_path_h = zeros(S) 
        end
        
        if !success_l
            @warn "Low-type solver failed, substituting minimal paths."
            c_path_l = fill(MIN_PATH_VALUE, S)
            s_path_l = zeros(S)
        end

        C_h_agg = sum(c_path_h)
        C_l_agg = sum(c_path_l)

        
        # High Type Transfers (forcing them to pay statutory rate, making transfer zero)
        if C_h_agg > MIN_PATH_VALUE
            total_transfer_h = solve_transfer_for_avg_tax(c_path_h, tau_s, avg_tau_target_h, alpha_rein=alpha_rein_h)
            transfers_h = total_transfer_h .* (c_path_h ./ C_h_agg) 
        else
            total_transfer_h = 0.0
            transfers_h = zeros(S)
        end
        
        # Low Type Transfers
        if C_l_agg > MIN_PATH_VALUE
            total_transfer_l = solve_transfer_for_avg_tax(c_path_l, tau_s, avg_tau_target_l, alpha_rein=alpha_rein_l)
            transfers_l = total_transfer_l .* (c_path_l ./ C_l_agg)
        else
            total_transfer_l = 0.0
            transfers_l = zeros(S)
        end


        # ---  Update Aggregate Capital ---

        K_supplied = pop_size_h * sum(s_path_h) + pop_size_l * sum(s_path_l) 
        
        # Adaptive Damping Setup: We use the *relative difference* between K_supplied and K
        K_difference_ratio = abs(K_supplied - K) / (K + 1e-10)
        
        # Set a threshold for when to jump (e.g., 0.1%)
        if K_difference_ratio < 0.002
             # If we are within 0.1% of K_supplied, jump with a larger omega
             omega_adaptive = 0.01 
        else
             # Otherwise, use the original small omega (0.0001) for the slow crawl
             omega_adaptive = 0.001 
        end
        
        K_new = (1 - omega_adaptive) * K + omega_adaptive * K_supplied

        # Store the updated capital value
        push!(k_path, K_new)
        
        # ---  Check Convergence ---
        error = abs(K_new - K) / (abs(K) + 1e-10) 


        # --- Verify Market Clearing condition ---
        Y, N = production(K_new, H_total, L_total, p)
        
        # 1. Aggregate consumption and spending using population weights
        C_total    = pop_size_h * C_h_agg + pop_size_l * C_l_agg
        total_transfers_agg = pop_size_h * total_transfer_h + pop_size_l * total_transfer_l
        
        G_total = pop_size_h * tau_s * C_h_agg + pop_size_l * tau_s * C_l_agg - total_transfers_agg

        # Calculate the aggregate *flow* of savings from household decisions.
        # In a closed economy, this is simply income minus consumption and taxes.
        S_flow_agg = Y - C_total - G_total

        # In steady state, this savings flow must equal replacement investment.
        I_required_ss = p.delta * K
        error_MC_abs = S_flow_agg - I_required_ss
        
        # Calculate relative error
        error_MC = error_MC_abs / (Y + 1e-10) 
        
        # MC diagnostic (Adjust uses print)
        uses = C_total + I_required_ss + G_total

        
        println("Y: $(round(Y, digits=2)), C: $(round(C_total, digits=2)), I: $(round(I_required_ss, digits=2)), G: $(round(G_total, digits=2)), Uses: $(round(uses, digits=2))")
        println("Iter: $i | K_old: $(round(K, digits=4)) | K_supplied: $(round(K_supplied, digits=4)) | Error: $error | G: $G_total")
        println("Market-Clearing:", error_MC)
        if (error < tol) && (abs(error_MC) < tol_mc)
            println("\nConvergence reached after $i iterations.")
            println("Steady-State Capital (K_ss): ", K_new)
            println("Market-Clearing:", error_MC)
            println("Y: $(round(Y, digits=2)), C: $(round(C_total, digits=2)), I: $(round(I_required_ss, digits=2)), G: $(round(G_total, digits=2)), Uses: $(round(uses, digits=2))")
            println("Iter: $i | K_old: $(round(K, digits=4)) | K_supplied: $(round(K_supplied, digits=4)) | Error: $error ")

            # You can return a dictionary or struct with all final SS variables here
            # Return the last calculated K and the full paths
            return (K_ss = K_new, path = k_path, c_path_h = c_path_h, c_path_l = c_path_l, s_path_h = s_path_h,
                    s_path_l = s_path_l, transfers = total_transfers_agg, savings_flow = S_flow_agg)
        end

        K = K_new
    end
    
    @warn "Gauss-Seidel did not converge after $max_iter iterations."
    println("Market-Clearing:", error_MC)
        # Return the last calculated K and the full paths
        return (K_ss =  K, path = k_path, c_path_h = c_path_h, c_path_l = c_path_l, s_path_h = s_path_h,
                    s_path_l = s_path_l)

end

