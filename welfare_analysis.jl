"""
    calculate_transition_welfare(c_path_bl_h, c_path_bl_l, c_mat_scen_h, c_mat_scen_l, p)

Calculates the lifetime utility for every cohort (-54 to T) and expresses the
welfare change as a consumption equivalent variation (CEV) percentage.
"""

function calculate_transition_welfare(
    baseline::ScenarioResult,
    c_mat_scen_h::Matrix{Float64},
    c_mat_scen_l::Matrix{Float64},
    p::Params,
    p_scen::Params
)
    S = p.cohorts
    T = p.T

    # Obtain Relevant variables for computation
    c_path_bl_h = baseline.c_path_h
    c_path_bl_l = baseline.c_path_l

    
    # --- 1. Calculate Baseline Utilities ---
    utility_bl_h = calculate_lifetime_utility(c_path_bl_h, p.beta_h, p.sigma) # Use beta_h and sigma
    utility_bl_l = calculate_lifetime_utility(c_path_bl_l, p.beta_l, p.sigma) # Use beta_l and sigma

    # --- 2. Prepare for Scenario Utility Calculation ---
    num_cohorts = (S - 1) + T
    utility_scen_h = zeros(num_cohorts)
    utility_scen_l = zeros(num_cohorts)
    cohort_birth_years = -S+2:T

    c_mat_scen_h_padded = hcat(c_mat_scen_h, repeat(c_mat_scen_h[:, end], 1, S - 1))
    c_mat_scen_l_padded = hcat(c_mat_scen_l, repeat(c_mat_scen_l[:, end], 1, S - 1))

    # --- 3. Calculate Scenario Utilities for Each Cohort ---
    for (i, t_birth) in enumerate(cohort_birth_years)
        c_life_h = zeros(S)
        c_life_l = zeros(S)

        if t_birth <= 1 # Cohorts alive at t=1 ("Old")
            age_at_t1 = 2 - t_birth # Age in period t=1
            periods_in_baseline = age_at_t1 - 1
            periods_in_transition = S - periods_in_baseline

            # Copy baseline consumption history
            if periods_in_baseline > 0
                c_life_h[1:periods_in_baseline] = c_path_bl_h[1:periods_in_baseline]
                c_life_l[1:periods_in_baseline] = c_path_bl_l[1:periods_in_baseline]
            end

            # Copy transition/new-steady-state consumption future
            # Use the padded matrix which extends beyond T
            for k in 1:periods_in_transition # Loop over remaining life periods (k=1 is t=1)
                current_age = age_at_t1 + k - 1
                current_time_idx = k # Time index (1 to T, then repeats last column)
                c_life_h[current_age] = c_mat_scen_h_padded[current_age, current_time_idx]
                c_life_l[current_age] = c_mat_scen_l_padded[current_age, current_time_idx]
            end

        else # Cohorts born t_birth >= 2 ("New")
             # These cohorts experience only the transition/new SS environment
             for age in 1:S # Loop over their age
                 time_in_economy = t_birth + age - 1 # Calendar time when they are 'age'
                 # Use the padded matrix index for calendar time
                 c_life_h[age] = c_mat_scen_h_padded[age, time_in_economy]
                 c_life_l[age] = c_mat_scen_l_padded[age, time_in_economy]
             end
        end
        
        # Basic safeguard against zero consumption before utility calculation
        replace!(c_life_h, 0.0 => 1e-10) 
        replace!(c_life_l, 0.0 => 1e-10)

        utility_scen_h[i] = calculate_lifetime_utility(c_life_h, p_scen.beta_h, p_scen.sigma)
        utility_scen_l[i] = calculate_lifetime_utility(c_life_l, p_scen.beta_l, p_scen.sigma)
    end

    # --- 4. Calculate Consumption Equivalent Variation (CEV) ---
    log_case_tolerance = 1e-9
    
    # Define a helper function for CEV calculation
    function calculate_cev(u_scen, u_bl, beta, sigma, S)
        if u_bl == 0.0 # Avoid division by zero, though unlikely with CRRA utility
             return u_scen > 0.0 ? Inf : (u_scen < 0.0 ? -Inf : 0.0)
        end
        # Handle cases where utilities might have different signs (problematic)
        if sign(u_scen) != sign(u_bl) && abs(sigma - 1.0) > log_case_tolerance
             @warn "Baseline and scenario utilities have different signs for non-log case. CEV is ill-defined."
             return NaN
        end

        cev_pct = 0.0
        if abs(sigma - 1.0) < log_case_tolerance # Log utility case
            beta_sum = (1.0 - beta^S) / (1.0 - beta) # Sum of beta^j terms
             # Ensure beta_sum is not zero
             if beta_sum == 0.0; return NaN; end
             # Handle potential overflow/underflow with exp
             exponent = (u_scen - u_bl) / beta_sum
             if exponent > 700; return Inf; end # Prevent exp overflow
             if exponent < -700; return -100.0; end # Prevent exp underflow (close to -1)
             cev_pct = (exp(exponent) - 1.0) * 100.0
        else # General CRRA case (sigma != 1)
             # Handle potential issues with negative bases if 1/(1-sigma) is fractional
             ratio = u_scen / u_bl
             if ratio < 0 && abs( (1.0 / (1.0 - sigma)) % 1.0 ) > 1e-9 # Base is negative, exponent fractional
                 @warn "Cannot calculate CEV: Negative utility ratio with fractional exponent."
                 return NaN
             end
             # Handle potential division by zero in exponent if sigma = 1 (already covered by log case)
             power = 1.0 / (1.0 - sigma)
             
             # Handle potential overflow if ratio^power is huge
             try
                 cev_pct = (ratio^power - 1.0) * 100.0
             catch e
                 if isa(e, DomainError)
                     @warn "Domain error during CEV calculation (ratio=$ratio, power=$power). Returning NaN."
                     return NaN
                 elseif isa(e, OverflowError)
                      @warn "Overflow error during CEV calculation (ratio=$ratio, power=$power). Returning Inf."
                      return Inf # Or NaN depending on desired behavior
                 else
                     rethrow(e)
                 end
             end
        end
        return cev_pct
    end

    welfare_change_h = [ calculate_cev(u, utility_bl_h, p.beta_h, p.sigma, S) for u in utility_scen_h ]
    welfare_change_l = [ calculate_cev(u, utility_bl_l, p.beta_l, p.sigma, S) for u in utility_scen_l ]
    
    return cohort_birth_years, welfare_change_h, welfare_change_l
end


# ---------------------------- # ----------------------------
# SENSITIVITY ANALYSIS
# ---------------------------- # ----------------------------
# Ensure all necessary functions are included/available:
# create_params (updated version), solve_steady_state, solve_transition_path,
# calculate_lifetime_utility, implied_K_from_MPK (if used), etc.
# Also ensure necessary structs like ScenarioResult are defined.

"""
    analyze_long_run_welfare_full_transition(baseline, share_high, share_low, H_total, L_total, share_ls_grid_coarse; ss_solver_options, tp_solver_options)

Analyzes long-run welfare by running the full transition path for each policy composition (share_ls)
in the provided grid. Calculates CEV by comparing the utility in the *new* steady state
(reached at the end of the transition) to the baseline utility. Stores raw CEV and K_ss results globally.
"""

function analyze_long_run_welfare_full_transition(
    baseline::ScenarioResult,
    share_high::Float64,
    share_low::Float64,
    H_total::Float64,
    L_total::Float64,
    share_ls_grid_coarse::AbstractVector{Float64};
    # Pass solver options for both steady-state and transition
    ss_solver_options::NamedTuple = (omega=0.01, max_iter=5000, tol=1e-6, tol_mc=1e-5),
    tp_solver_options::NamedTuple = (tol_k = 1e-5, tol_mc = 5e-4, max_iter = 150)
)
    # Declare global variables for storage (ensure this is intended behavior)
    global raw_cev_h, raw_cev_l, raw_k_ss_ratio 
    println("\n--- Running Full Transition Sensitivity Analysis for Long-Run Welfare ---")

    # Extract necessary baseline info
    p_base = baseline.p
    k_ss_bl = baseline.k_ss
    c_path_h_bl = baseline.c_path_h
    c_path_l_bl = baseline.c_path_l
    s_path_h_bl = baseline.s_path_h
    s_path_l_bl = baseline.s_path_l
    # Calculate baseline utilities using correct betas and sigma
    baseline_utility_h = calculate_lifetime_utility(c_path_h_bl, p_base.beta_h, p_base.sigma)
    baseline_utility_l = calculate_lifetime_utility(c_path_l_bl, p_base.beta_l, p_base.sigma)

    # Initialize storage for results across the share_ls grid
    utility_h_results = Float64[]
    utility_l_results = Float64[]
    k_ss_results = Float64[]

    # --- Loop over each policy composition (share_ls) ---
    for share_lump_sum in share_ls_grid_coarse
        println("\nSolving transition for policy with share_ls = $(round(share_lump_sum, digits=3))...")

        # 1. Create parameters for this specific scenario
        p_scenario = create_params(p_base; # Use updated create_params
                                   share_ls = share_lump_sum
                                   # Ensure other relevant parameters (like epsilon) are correct
                                   )

        # 2. Solve for the *target* steady state under this scenario's parameters
        #    This gives us K_new_ss and the steady-state consumption paths C_path_new_ss_*
        println("  Solving target steady state for share_ls = $(round(share_lump_sum, digits=3))...")
        # Use a reasonable k_initial guess, maybe the baseline K or previous scenario's K
        k_init_guess_scen = isempty(k_ss_results) ? k_ss_bl : k_ss_results[end]

        scenario_ss_results = solve_steady_state(p_scenario,
                                                 k_initial=k_init_guess_scen,
                                                 tau_s=p_scenario.tau_s,
                                                 # Assuming zero alpha_rein for this analysis loop
                                                 alpha_rein_h=0.0, alpha_rein_l=0.0,
                                                 # High pay full tax, Low get transfer target
                                                 avg_tau_target_h=p_scenario.tau_s,
                                                 avg_tau_target_l=0.0;
                                                 ss_solver_options... # Pass solver options
                                                 )
        k_ss_new = scenario_ss_results.K_ss
        c_path_h_new_ss = scenario_ss_results.c_path_h # SS consumption path for new SS
        c_path_l_new_ss = scenario_ss_results.c_path_l # SS consumption path for new SS

        # 3. Solve the full transition path from baseline to this new steady state
        println("  Solving transition path for share_ls = $(round(share_lump_sum, digits=3))...")
        # Note: We pass c_path_*_new_ss primarily for consistency checks or if needed
        # by the transition solver, but the core calculation uses the paths derived during iteration.
        transition_results = solve_transition_path(
            k_ss_bl, k_ss_new,
            c_path_h_bl, c_path_l_bl,
            c_path_h_new_ss, c_path_l_new_ss, # Pass target SS consumption paths
            s_path_h_bl, s_path_l_bl,
            p_scenario, # Use scenario parameters
            share_high, share_low;
            tau_s = p_scenario.tau_s,
            alpha_rein_h = 0.0, # Consistent with SS solve
            alpha_rein_l = 0.0,
            avg_tau_target_h = p_scenario.tau_s, # Consistent with SS solve
            avg_tau_target_l = 0.0,            # Consistent with SS solve
            tp_solver_options... # Pass transition solver options
        )

        # The transition solver returns the paths reached *at the end*
        # These correspond to the new steady state.
        # We need the final steady-state consumption paths to calculate long-run utility.
        # It's simpler and more robust to just use the paths from scenario_ss_results.

        # 4. Calculate Long-Run Utility using the NEW steady-state consumption paths
        utility_h = calculate_lifetime_utility(c_path_h_new_ss, p_scenario.beta_h, p_scenario.sigma)
        utility_l = calculate_lifetime_utility(c_path_l_new_ss, p_scenario.beta_l, p_scenario.sigma)

        # 5. Store results for this share_ls value
        push!(utility_h_results, utility_h)
        push!(utility_l_results, utility_l)
        push!(k_ss_results, k_ss_new) # Store the K_ss for this scenario

    end # End loop over share_ls_grid_coarse

    println("\n--- Full Transition Sensitivity Analysis Complete ---")

    # Calculate welfare ratios for Pareto Frontier plot

    raw_welfare_ratio_h = utility_h_results ./ baseline_utility_h
    raw_welfare_ratio_l = utility_l_results ./ baseline_utility_l


    # --- 6. Calculate CEV and Capital Ratios ---
    # Define the CEV helper function (ensure it's accessible or copy it here)
    function calculate_cev(u_scen, u_bl, beta, sigma, S)
         # ... (Implementation as provided previously) ...
         if u_bl == 0.0; return u_scen > 0.0 ? Inf : (u_scen < 0.0 ? -Inf : 0.0); end
         if sign(u_scen) != sign(u_bl) && abs(sigma - 1.0) > 1e-9; @warn "..."; return NaN; end
         cev_pct = 0.0
         if abs(sigma - 1.0) < 1e-9
             beta_sum = (1.0 - beta^S) / (1.0 - beta); if beta_sum == 0.0; return NaN; end
             exponent = (u_scen - u_bl) / beta_sum
             if exponent > 700; return Inf; elseif exponent < -700; return -100.0; end
             cev_pct = (exp(exponent) - 1.0) * 100.0
         else
             ratio = u_scen / u_bl
             if ratio < 0 && abs( (1.0 / (1.0 - sigma)) % 1.0 ) > 1e-9; @warn "..."; return NaN; end
             power = 1.0 / (1.0 - sigma)
             try; cev_pct = (ratio^power - 1.0) * 100.0
             catch e; @warn "..."; return isa(e, OverflowError) ? Inf : NaN; end
         end
         return cev_pct
    end

    raw_cev_h = [ calculate_cev(u, baseline_utility_h, p_base.beta_h, p_base.sigma, p_base.cohorts) for u in utility_h_results ]
    raw_cev_l = [ calculate_cev(u, baseline_utility_l, p_base.beta_l, p_base.sigma, p_base.cohorts) for u in utility_l_results ]
    raw_k_ss_ratio = (k_ss_results ./ k_ss_bl) .* 100 # Calculate ratio to baseline

    # Run the interactive plotting function (assuming it exists and uses globals)
    plot_ss_welfare_smoothed(0.005) 

    # Pareto Frontier Plot
    # Data for the plot
    x_data = raw_welfare_ratio_l
    y_data = raw_welfare_ratio_h

    # Create the scatter plot
    p_frontier = scatter(x_data, y_data,
        xlabel = "Low-Income Welfare (Scenario / Baseline)",
        ylabel = "High-Income Welfare (Scenario / Baseline)",
        title = "Steady-State Welfare Frontier",
        label = "Policy Scenarios",
        marker = :circle,
        markersize = 5,
        markerstrokecolor = :auto,
        guidefontsize = 12,
        tickfontsize = 10,
        legend = :topleft,
        aspect_ratio = :equal # Ensures the 45° line is visually correct
    )

    # Determine plot limits to draw the 45-degree line across the full range
    all_vals = [x_data; y_data]
    min_val = minimum(all_vals) 
    max_val = maximum(all_vals) 
    
    # Add the 45-degree line for reference
    #plot!(p_frontier, [min_val, max_val], [min_val, max_val],
    #    linestyle = :dash,
    #    color = :black,
    #    linewidth = 2,
    #    label = "45° Line"
    #)

    # Display and save the plot
    display(p_frontier)
    savefig(p_frontier, joinpath(fig_path, "welfare_frontier.pdf"))

end

# --- Ensure plot_ss_welfare_smoothed is defined as before ---
# It should use the global raw_cev_h, raw_cev_l, raw_k_ss_ratio variables.
# function plot_ss_welfare_smoothed(plot_step_size::Float64) ... end

"""
Interactive function to plot the smoothed CEV results on demand.
"""
function plot_ss_welfare_smoothed(plot_step_size::Float64)
    # Ensure raw data is available
    if !@isdefined(raw_cev_h) || length(raw_cev_h) < 2
        @warn "Raw welfare data not found. Please run analyze_long_run_welfare first."
        return nothing
    end
    
    # 1. Create cubic spline interpolation objects from the coarse results
    itp_h = CubicSplineInterpolation(share_ls_grid_coarse, raw_cev_h)
    itp_l = CubicSplineInterpolation(share_ls_grid_coarse, raw_cev_l)
    itp_k = CubicSplineInterpolation(share_ls_grid_coarse, raw_k_ss_ratio) 

    # 2. Create a finer grid based on the requested step size
    share_ls_grid_fine = 0.0:plot_step_size:1.0

    # 3. Evaluate the splines on the finer grid to get smooth data
    cev_h_smooth = itp_h.(share_ls_grid_fine)
    cev_l_smooth = itp_l.(share_ls_grid_fine)
    k_ss_ratio_smooth = itp_k.(share_ls_grid_fine)
    # --- Create two separate plots USING THE SMOOTHED DATA ---
    p_h = plot(share_ls_grid_fine, cev_h_smooth,
               xlabel="Lump-Sum Transfer Composition",
               ylabel="Welfare Change (% Consumption Eq.)",
               linewidth=2,
               legend=false,
               color=:blue,
               guidefontsize=12,
               tickfontsize=10,
               legendfontsize=10)
               
    p_l = plot(share_ls_grid_fine, cev_l_smooth,
               xlabel="Lump-Sum Transfer Composition",
               ylabel="Welfare Change (% Consumption Eq.)",
               linewidth=2,
               legend=false,
               color=:red,
               guidefontsize=12,
               tickfontsize=10,
               legendfontsize=10)

    combined = plot(share_ls_grid_fine, cev_h_smooth,
               xlabel="Lump-Sum Transfer Composition",
               ylabel="Welfare Change (% Consumption Eq.)",
               linewidth=2,
               label="High-Income",
               color=:blue,
               guidefontsize=12,
               tickfontsize=10,
               legendfontsize=10)

    plot!(combined, share_ls_grid_fine, cev_l_smooth,
               xlabel="Lump-Sum Transfer Composition",
               ylabel="Welfare Change (% Consumption Eq.)",
               linewidth=2,
               label = "Low-Income",
               legend=:bottomleft,
               color=:red,
               guidefontsize=12,
               tickfontsize=10,
               legendfontsize=10)

        p_k = plot(share_ls_grid_fine, k_ss_ratio_smooth,
               xlabel="Lump-Sum Transfer Composition",
               ylabel="Steady-State Capital (Baseline = 100)",
               linewidth=2,
               legend=false,
               color=:purple, # Choose a color
               guidefontsize=12,
               tickfontsize=10,
               legendfontsize=10)

    display(p_h)
    display(p_l)
    display(p_k)
    savefig(p_h, joinpath(fig_path, "long_run_welfare_h_smooth.pdf"))
    savefig(p_l, joinpath(fig_path, "long_run_welfare_l_smooth.pdf"))
    savefig(combined, joinpath(fig_path, "long_run_welfare_smooth.pdf"))
    savefig(p_k, joinpath(fig_path, "long_run_capital_ratio_smooth.pdf")) # Use pdf
    


    return nothing
end

