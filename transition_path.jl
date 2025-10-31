# ---------------------------- # ----------------------------
#   Personalized Final Consumption Tax, Regressivity, and Intergenerational Welfare
#   Simulation Code - Transition Path
#   Gabriel Marin, Anahuac University
#   This Julia script simulates the transition path using guess
#   for steady-state capital
# ---------------------------- # ----------------------------


"""
    get_aggregate_paths(K_path, C_path_h_guess, C_path_l_guess, s_path_old_ss_h, s_path_old_ss_l, p, ...)

Given a guess for the K path, solves all HH problems and returns the resulting
aggregate savings path (K_supplied_path) and aggregate consumption paths.
This version is "self-healing" and consistent with the steady-state solver.
"""

function get_aggregate_paths(
    K_path::Vector{Float64},
    C_path_h_guess::Matrix{Float64},
    C_path_l_guess::Matrix{Float64},
    s_path_old_ss_h::Vector{Float64},
    s_path_old_ss_l::Vector{Float64},
    p::Params,
    share_high::Float64, 
    share_low::Float64,
    T_path_h_guess::Matrix{Float64}, # <-- ADDED
    T_path_l_guess::Matrix{Float64};
    min_consumption::Float64 = 0.0000000001
    # Note: policy keywords were removed
)

    S = p.cohorts; T = p.T
    n_adults = S - 2; labor_supply_h = share_high * n_adults; labor_supply_l = share_low * n_adults
    total_horizon = T + S - 1
    K_path_padded = [K_path; fill(K_path[end], S - 1)]

    r_path = zeros(total_horizon); w_path_h = zeros(total_horizon); w_path_l = zeros(total_horizon)
    for t in 1:total_horizon
        mpk = ret(K_path_padded[t], labor_supply_h, labor_supply_l, p)
        r_path[t] = mpk - p.delta
        w_path_h[t], w_path_l[t] = wages(K_path_padded[t], labor_supply_h, labor_supply_l, p)
    end
    tau_path = fill(p.tau_s, total_horizon)
    
    T_path_h_padded = zeros(S, total_horizon)
    T_path_l_padded = zeros(S, total_horizon)

    T_path_h_padded[:, 1:T] = T_path_h_guess;
    T_path_h_padded[:, T+1:end] .= T_path_h_guess[:, end]

    T_path_l_padded[:, 1:T] = T_path_l_guess;
    T_path_l_padded[:, T+1:end] .= T_path_l_guess[:, end]
    
    C_mat_h = zeros(S, T); S_mat_h = zeros(S, T)
    C_mat_l = zeros(S, T); S_mat_l = zeros(S, T)
    overall_success = true

    function solve_and_place!(C_mat, S_mat, s_path_old, w_path_full, r_path_full, tau_path_full, T_path_full_padded, beta_cohort)
        S = size(C_mat, 1); T = size(C_mat, 2); n_adults = S - 2
        e_path, _ = child_endowments(w_path_full, w_path_full)
        e_pay_adult_path = e_path ./ n_adults

        # Solving transition for those alive in the period of policy change
        for j_start in 2:S
            rem_life = S - j_start + 1
            transfers_slice = [T_path_full_padded[j_start + i - 1, i] for i in 1:rem_life]
            wages_slice = w_path_full[1:rem_life]
            r_slice = r_path_full[1:rem_life]
            tau_slice = tau_path_full[1:rem_life]
            e_pay_slice = e_pay_adult_path[1:rem_life]
            lifetime_wages = zeros(rem_life)
            num_working_years_left = (S - 1) - j_start + 1
            if num_working_years_left > 0; lifetime_wages[1:num_working_years_left] = wages_slice[1:num_working_years_left]; end
            lifetime_e_pay = zeros(rem_life)
            if num_working_years_left > 0; lifetime_e_pay[1:num_working_years_left] = e_pay_slice[1:num_working_years_left]; end
            
            c, s, success = solve_cohort_lifetime_robust(j_start, s_path_old[j_start-1], 0.0, lifetime_e_pay, transfers_slice, lifetime_wages, r_slice, tau_slice, beta_cohort, p)
            
            if !success
                @warn "Solver failed for old cohort j_start=$j_start. Substituting budget-consistent annuity path."
                overall_success = false

                # --- Calculate Present Value of Lifetime Resources ---
                pv_resources = (j_start == 1) ? 0.0 : s_path_old[j_start-1]
                discount_factor = 1.0

                for j in 1:rem_life
                    age = j_start + j - 1
                    lump_sum_transfer = p.share_ls * transfers_slice[j]
                    forced_savings_transfer = (1.0 - p.share_ls) * transfers_slice[j]
                    
                    # Discount future income streams to the present (period 1 of their remaining life)
                    income = (2 <= age <= S-1) ? lifetime_wages[j] + lump_sum_transfer - lifetime_e_pay[j] : lump_sum_transfer
                    pv_resources += (income + (1.0 + r_slice[j]) * forced_savings_transfer) / discount_factor
                    
                    if j < rem_life; discount_factor *= (1.0 + r_slice[j+1]); end
                end

                # --- Calculate Present Value of Annuity Factor ---
                pv_annuity_factor = 0.0
                discount_factor = 1.0
                for j in 1:rem_life
                    pv_annuity_factor += (1.0 + tau_slice[j]) / discount_factor
                    if j < rem_life; discount_factor *= (1.0 + r_slice[j+1]); end
                end

                # --- Solve for the affordable constant consumption ---
                c_annuity = max(min_consumption, pv_resources / (pv_annuity_factor + 1e-9))
                c = fill(c_annuity, rem_life)
                
                # --- Recalculate savings path based on this new c ---
                s = zeros(rem_life)
                for j in 1:rem_life
                    age = j_start + j - 1
                    savings_carried = (j == 1) ? s_path_old[j_start] : s[j-1]
                    lump_sum_transfer = p.share_ls * transfers_slice[j]
                    forced_savings_transfer = (1.0 - p.share_ls) * transfers_slice[j]
                    income = (2 <= age <= S-1) ? lifetime_wages[j] + lump_sum_transfer - lifetime_e_pay[j] : lump_sum_transfer
                    s[j] = (1.0 + r_slice[j]) * (savings_carried + forced_savings_transfer) + income - (1.0 + tau_slice[j]) * c[j]
                end
                # By construction, s[end] should be very close to 0.
            end

            for i in 1:length(c); if (i <= T); C_mat[j_start + i - 1, i] = c[i]; S_mat[j_start + i - 1, i] = s[i]; end; end
        end
        
        for t_birth in 1:T
            wages_slice = w_path_full[t_birth:(t_birth + S - 1)]
            e_pay_slice = e_pay_adult_path[t_birth:(t_birth + S - 1)]
            transfers_slice = [T_path_full_padded[i, t_birth + i - 1] for i in 1:S]
            r_slice = r_path_full[t_birth:(t_birth + S - 1)]
            tau_slice = tau_path_full[t_birth:(t_birth + S - 1)]
            c, s, success = solve_cohort_lifetime_robust(1, 0.0, e_path[t_birth], e_pay_slice, transfers_slice, wages_slice, r_slice, tau_slice, beta_cohort, p)
            if !success
                @warn "Solver failed for old cohort j_start=$j_start. Substituting budget-consistent annuity path."
                overall_success = false

                # --- Calculate Present Value of Lifetime Resources ---
                pv_resources = (j_start == 1) ? 0.0 : s_path_old[j_start]
                discount_factor = 1.0

                for j in 1:rem_life
                    age = j_start + j - 1
                    lump_sum_transfer = p.share_ls * transfers_slice[j]
                    forced_savings_transfer = (1.0 - p.share_ls) * transfers_slice[j]
                    
                    # Discount future income streams to the present (period 1 of their remaining life)
                    income = (2 <= age <= S-1) ? lifetime_wages[j] + lump_sum_transfer - lifetime_e_pay[j] : lump_sum_transfer
                    pv_resources += (income + (1.0 + r_slice[j]) * forced_savings_transfer) / discount_factor
                    
                    if j < rem_life; discount_factor *= (1.0 + r_slice[j+1]); end
                end

                # --- Calculate Present Value of Annuity Factor ---
                pv_annuity_factor = 0.0
                discount_factor = 1.0
                for j in 1:rem_life
                    pv_annuity_factor += (1.0 + tau_slice[j]) / discount_factor
                    if j < rem_life; discount_factor *= (1.0 + r_slice[j+1]); end
                end

                # --- Solve for the affordable constant consumption ---
                c_annuity = max(min_consumption, pv_resources / (pv_annuity_factor + 1e-9))
                c = fill(c_annuity, rem_life)
                
                # --- Recalculate savings path based on this new c ---
                s = zeros(rem_life)
                for j in 1:rem_life
                    age = j_start + j - 1
                    savings_carried = (j == 1) ? s_path_old[j_start] : s[j-1]
                    lump_sum_transfer = p.share_ls * transfers_slice[j]
                    forced_savings_transfer = (1.0 - p.share_ls) * transfers_slice[j]
                    income = (2 <= age <= S-1) ? lifetime_wages[j] + lump_sum_transfer - lifetime_e_pay[j] : lump_sum_transfer
                    s[j] = (1.0 + r_slice[j]) * (savings_carried + forced_savings_transfer) + income - (1.0 + tau_slice[j]) * c[j]
                end
                # By construction, s[end] should be very close to 0.
            end
            for i in 1:length(c); time = t_birth + i - 1; if (time <= T); C_mat[i, time] = c[i]; S_mat[i, time] = s[i]; end; end
        end
    end
    
    solve_and_place!(C_mat_h, S_mat_h, s_path_old_ss_h, w_path_h, r_path, tau_path, T_path_h_padded, p.beta_h)
    solve_and_place!(C_mat_l, S_mat_l, s_path_old_ss_l, w_path_l, r_path, tau_path, T_path_l_padded, p.beta_l)
    
    K_supplied_path = zeros(T)
    for t in 1:(T-1); K_supplied_path[t+1] = share_high * sum(S_mat_h[:, t]) + share_low * sum(S_mat_l[:, t]); end
    
    # Return relevant variables
    return K_supplied_path, C_mat_h, C_mat_l, S_mat_h, S_mat_l, overall_success
end

function solve_transition_path(
    K_old_ss::Float64,
    K_new_ss::Float64,
    c_path_old_ss_h::Vector{Float64},
    c_path_old_ss_l::Vector{Float64},
    c_path_new_ss_h::Vector{Float64},
    c_path_new_ss_l::Vector{Float64},
    s_path_old_ss_h::Vector{Float64},
    s_path_old_ss_l::Vector{Float64},
    p_new::Params,
    share_high::Float64,
    share_low::Float64;
    tau_s::Float64,
    alpha_rein_h::Float64 = 0.0,      
    alpha_rein_l::Float64 = 0.0,      
    avg_tau_target_h::Float64,        
    avg_tau_target_l::Float64,        
    tol_k::Float64 = 1e-4,
    tol_mc::Float64 = 1e-4,
    max_iter::Int = 3000
)
    T = p_new.T; S = p_new.cohorts;
    n_adults = S - 2; labor_supply_h = share_high * n_adults; labor_supply_l = share_low * n_adults

    println("--- Solving for the Transition Path (Modified Return) ---")

    # --- Step 1: High-Quality Initial Guess ---
    println("Pre-computing a high-quality initial guess...")
    gamma = 0.25; t_grid = 0:(T-1); growth_shape = (t_grid ./ (T - 1)) .^ gamma
    K_path_interp = K_old_ss .+ (K_new_ss - K_old_ss) .* growth_shape
    K_path_interp[1] = K_old_ss
    
    C_path_h = zeros(S, T); C_path_l = zeros(S, T)
    for j in 1:S
        c_interp_h = c_path_old_ss_h[j] .+ (c_path_new_ss_h[j] - c_path_old_ss_h[j]) .* growth_shape
        c_interp_l = c_path_old_ss_l[j] .+ (c_path_new_ss_l[j] - c_path_old_ss_l[j]) .* growth_shape
        C_path_h[j, :] = c_interp_h
        C_path_l[j, :] = c_interp_l
    end

    println("  Refining the guess iteratively...")
    K_path_refined = copy(K_path_interp)
    for i_guess in 1:35
        T_path_h_guess = (tau_s - alpha_rein_h - avg_tau_target_h) .* C_path_h
        T_path_l_guess = (tau_s - alpha_rein_l - avg_tau_target_l) .* C_path_l
        K_supplied_refined, C_h_new, C_l_new, _, _, _ = get_aggregate_paths(
            K_path_refined, C_path_h, C_path_l, s_path_old_ss_h, s_path_old_ss_l,
            p_new, share_high, share_low, T_path_h_guess, T_path_l_guess)
        guess_err = maximum(abs.(K_path_refined[2:end] - K_supplied_refined[2:end]))
        println("  Pre-computation iter $i_guess | K Error: $guess_err")
        if guess_err < 2e-3; break; end
        guess_omega = 0.2
        K_path_refined = (1 - guess_omega) .* K_path_refined .+ guess_omega .* K_supplied_refined
        clamp!(K_path_refined, 1e-8, Inf); K_path_refined[1] = K_old_ss
        C_path_h = (1 - guess_omega) .* C_path_h .+ guess_omega .* C_h_new
        C_path_l = (1 - guess_omega) .* C_path_l .+ guess_omega .* C_l_new
    end
    
    println("Creating final blended guess for main loop...")
    blend_omega = 0.85
    K_path = blend_omega * K_path_refined + (1.0 - blend_omega) * K_path_interp
    K_path[1] = K_old_ss
    println("High-quality initial guess computed. Starting main iteration...")
    
    error_k = 1.0 
    C_mat_h_new, C_mat_l_new, S_mat_h_new, S_mat_l_new = C_path_h, C_path_l, zeros(S,T), zeros(S,T)

    # --- Step 2: Main Iteration Loop ---
    for i in 1:max_iter
        local omega
        if error_k > 0.1; omega = 0.10
        elseif error_k > 0.01; omega = 0.08
        else; omega = 0.03
        end

        T_mat_h_implied = (tau_s - alpha_rein_h - avg_tau_target_h) .* C_path_h
        T_mat_l_implied = (tau_s - alpha_rein_l - avg_tau_target_l) .* C_path_l
        
        K_target_path, C_mat_h_new, C_mat_l_new, S_mat_h_new, S_mat_l_new, success = get_aggregate_paths(
            K_path, C_path_h, C_path_l, s_path_old_ss_h, s_path_old_ss_l, p_new,
            share_high, share_low, T_mat_h_implied, T_mat_l_implied)
        
        error_k = maximum(abs.(K_path[2:T] - K_target_path[2:T]))

        Y_path = [production(K_path[t], labor_supply_h, labor_supply_l, p_new)[1] for t in 1:T]
        I_path = zeros(T)
        for t in 1:(T-1); I_path[t] = K_path[t+1] - (1.0 - p_new.delta) * K_path[t]; end
        I_path[T] = p_new.delta * K_path[T]
        C_path_agg_new = [share_high * sum(C_mat_h_new[:,t]) + share_low * sum(C_mat_l_new[:,t]) for t in 1:T]
        Transfers_path_guess = [share_high * sum(T_mat_h_implied[:, t]) + share_low * sum(T_mat_l_implied[:, t]) for t in 1:T]
        C_path_agg_guess = [share_high * sum(C_path_h[:,t]) + share_low * sum(C_path_l[:,t]) for t in 1:T]
        G_path_guess = (tau_s .* C_path_agg_guess) - Transfers_path_guess
        MC_error_path = (Y_path - C_path_agg_new - I_path - G_path_guess) ./ (Y_path .+ 1e-10)
        max_mc_error = maximum(abs.(MC_error_path))

        println("Iter: $i | Max K Error: $error_k | Max MC Error: $max_mc_error | Omega: $omega")

        if error_k < tol_k && max_mc_error < tol_mc
            println("\nTransition path converged after $i iterations.")
            # Populate and return a NamedTuple for easy access to results
            S_mat_h = S_mat_h_new; S_mat_l = S_mat_l_new
            S_flow_path_h = zeros(T); S_flow_path_l = zeros(T)
            K_stock_h_old_ss = share_high * sum(s_path_old_ss_h); K_stock_l_old_ss = share_low * sum(s_path_old_ss_l)
            K_stock_path_h = [share_high * sum(S_mat_h[:, t]) for t in 1:T]; K_stock_path_l = [share_low * sum(S_mat_l[:, t]) for t in 1:T]
            S_flow_path_h[1] = K_stock_path_h[1] - (1.0 - p_new.delta) * K_stock_h_old_ss
            S_flow_path_l[1] = K_stock_path_l[1] - (1.0 - p_new.delta) * K_stock_l_old_ss
            for t in 2:T
                S_flow_path_h[t] = K_stock_path_h[t] - (1.0 - p_new.delta) * K_stock_path_h[t-1]
                S_flow_path_l[t] = K_stock_path_l[t] - (1.0 - p_new.delta) * K_stock_path_l[t-1]
            end
            
            return (
                K_path = K_path,
                Y_path = Y_path,
                C_path_h = C_mat_h_new,
                C_path_l = C_mat_l_new,
                S_mat_h = S_mat_h_new,
                S_mat_l = S_mat_l_new,
                C_agg_path = C_path_agg_new,
                I_path = I_path,
                G_path = G_path_guess,
                T_path = Transfers_path_guess,
                MC_error = MC_error_path,
                s_flow_h = S_flow_path_h,
                s_flow_l = S_flow_path_l,
                converged = true
            )
        end

        K_path = (1 - omega) .* K_path .+ omega .* K_target_path
        K_path[1] = K_old_ss
        C_path_h = (1 - omega) .* C_path_h .+ omega .* C_mat_h_new
        C_path_l = (1 - omega) .* C_path_l .+ omega .* C_mat_l_new
    end

    @warn "Transition path did not converge after $max_iter iterations."
    # Also return a NamedTuple on failure
    S_mat_h = S_mat_h_new; S_mat_l = S_mat_l_new
    Y_path = [production(K_path[t], labor_supply_h, labor_supply_l, p_new)[1] for t in 1:T]
    C_path_agg_new = [share_high*sum(C_mat_h_new[:,t]) + share_low*sum(C_mat_l_new[:,t]) for t in 1:T]
    I_path = zeros(T)
    for t in 1:(T-1); I_path[t] = K_path[t+1] - (1.0 - p_new.delta) * K_path[t]; end
    I_path[T] = p_new.delta * K_path[T]
    Transfers_path_guess = [share_high * sum((tau_s - alpha_rein_h - avg_tau_target_h) .* C_path_h[:,t]) + share_low * sum((tau_s - alpha_rein_l - avg_tau_target_l) .* C_path_l[:,t]) for t in 1:T]
    G_path_guess = (tau_s .* C_path_agg_new) - Transfers_path_guess
    MC_error_path = (Y_path - C_path_agg_new - I_path - G_path_guess) ./ (Y_path .+ 1e-10)
    S_flow_path_h = zeros(T); S_flow_path_l = zeros(T)
    K_stock_h_old_ss = share_high * sum(s_path_old_ss_h); K_stock_l_old_ss = share_low * sum(s_path_old_ss_l)
    K_stock_path_h = [share_high * sum(S_mat_h[:, t]) for t in 1:T]; K_stock_path_l = [share_low * sum(S_mat_l[:, t]) for t in 1:T]
    S_flow_path_h[1] = K_stock_path_h[1] - (1.0 - p_new.delta) * K_stock_h_old_ss
    S_flow_path_l[1] = K_stock_path_l[1] - (1.0 - p_new.delta) * K_stock_l_old_ss
    for t in 2:T
        S_flow_path_h[t] = K_stock_path_h[t] - (1.0 - p_new.delta) * K_stock_path_h[t-1]
        S_flow_path_l[t] = K_stock_path_l[t] - (1.0 - p_new.delta) * K_stock_path_l[t-1]
    end

    return (
        K_path = K_path,
        Y_path = Y_path,
        C_path_h = C_mat_h_new,
        C_path_l = C_mat_l_new,
        S_mat_h = S_mat_h_new,
        S_mat_l = S_mat_l_new,
        C_agg_path = C_path_agg_new,
        I_path = I_path,
        G_path = G_path_guess,
        T_path = Transfers_path_guess,
        MC_error = MC_error_path,
        s_flow_h = S_flow_path_h,
        s_flow_l = S_flow_path_l,
        converged = false
    )
end