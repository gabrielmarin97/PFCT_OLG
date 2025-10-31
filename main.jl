# ---------------------------- # ----------------------------
#   Personalized Final Consumption Tax, Regressivity, and Intergenerational Welfare
#   Simulation Code - Main Script
#   Gabriel Marin, Anahuac University
#   This Julia script calls all the subroutines to solve the simulation
#   Will first compute baseline steady-state (lump-sum) and will
#   compare with entirely capital transfer and a convex combination of both
# ---------------------------- # ----------------------------
 
    # Required packages
    using NLsolve
    using Statistics
    using Plots
    using Dates
    using Interpolations
    using DataFrames
    using PrettyTables
    using Printf

    # Default font for all plots
    default(fontfamily="Palatino")
    # Set floating precision
    setprecision(BigFloat, 256)

    # Setup required parametrization
    include("model_setup.jl")
    
    # Call production and household problem subroutines
    include("production.jl")
    include("household_problem.jl")

    # Call steady-state subroutines
    include("steady_state.jl") # Solves for Steady-State using Gauss-Siedel
    include("ss_scenario_solver.jl") # Stores steady-state results and computes relevant ratios and tables

    # Call for transition path subroutines
    include("transition_path.jl") # Solves for transition path using steady-state end points
    include("transition_plots.jl") # Uses the transition path results and plots wrt baseline

    # Call for welfare analysis subroutines
    include("welfare_analysis.jl")

    # Relevant Overleaf paths for tables and figures
    fig_path = "/Users/gmm/Dropbox/Apps/Overleaf/General PFCT-Paper One-Good Model/Figures/"
    tab_path = "/Users/gmm/Dropbox/Apps/Overleaf/General PFCT-Paper One-Good Model/Tables/"

    # Initial demographic parametrization
    p_base = create_params() # Create the absolute base parameters once
    S = p_base.cohorts
    n_adults = S - 2
    share_high = 0.25
    share_low = 1.0 - share_high
    H_total = share_high * n_adults
    L_total = share_low * n_adults

    # Solve for implied epsilon to target wage gap consistent with literature
    implied_eps = solve_for_epsilon(3.90, H_total, L_total) 
    p_base = create_params(epsilon = implied_eps)
    # Common solver options
    common_solver_options = (omega=0.01, max_iter=15000, tol=1e-7, tol_mc=0.0005)
    tp_solver_options = (tol_k = 1e-6, tol_mc = 0.0005, max_iter = 5000)
    # ---------------------------- # ----------------------------
    # Baseline Steady-State: General Tax, No Transfer
    # ---------------------------- # ----------------------------

    # Implied capital stock from SS Euler
    implied_k = implied_K(((1/p_base.beta_l)-1), H_total, L_total, p_base);
    baseline = setup_and_solve_scenario(
        p_base, share_high, implied_eps;
        scenario_label = "Baseline",
        share_ls_override = 1.0,
        avg_tau_target_h = p_base.tau_s, # High pay full tax (zero transfer)
        avg_tau_target_l = p_base.tau_s,       # Low get transfer to make avg tax zero
        k_initial_guess = implied_k, 
        solver_options = common_solver_options
    );

    # Write LaTeX Table with relevant ratios
    texfile = joinpath(tab_path, "baseline_ratios_model_vs_data.tex")
    write_baseline_latex(baseline, baseline.k_ss, baseline.y, p_base;
                                share_high = share_high, share_low = share_low,
                                filepath = texfile,
                                caption = "Baseline steady-state: Model vs Data.",
                                label = "tab:baseline_model_data",
                                data_map = data_map)
    println("Wrote LaTeX table to: ", texfile)

    # ---------------------------- # ----------------------------
    # Scenario Steady-State Simulation
    # ---------------------------- # ----------------------------

    # --- Scenario 1 (Lump-Sum Transfer to Low-Income)
    scenario1 = setup_and_solve_scenario(
        p_base, share_high, implied_eps;
        scenario_label = "Scenario 1",
        share_ls_override = 1.0, # Policy uses lump-sum
        # Statutory rate remains the same tau_s
        # Keep alpha_rein defaults (0.0)
        avg_tau_target_h = p_base.tau_s, # High pay full tax (zero transfer)
        avg_tau_target_l = 0.0,       # Low get transfer to make avg tax zero
        k_initial_guess = baseline.k_ss, 
        solver_options = common_solver_options
    );

    # --- Scenario 2 (Capital Transfer to Low-Income)
    scenario2 = setup_and_solve_scenario(
        p_base, share_high, implied_eps;
        scenario_label = "Scenario 2",
        share_ls_override = 0.0, # Policy uses lump-sum
        # Statutory rate remains the same tau_s
        # Keep alpha_rein defaults (0.0)
        avg_tau_target_h = p_base.tau_s, # High pay full tax (zero transfer)
        avg_tau_target_l = 0.0,       # Low get transfer to make avg tax zero
        k_initial_guess = baseline.k_ss, # Start from baseline K
        solver_options = common_solver_options
    );

    # --- Scenario 2 (Hybrid Transfer to Low-Income)
    scenario3 = setup_and_solve_scenario(
        p_base, share_high, implied_eps;
        scenario_label = "Scenario 3",
        share_ls_override = 0.50, # Policy uses lump-sum
        # Statutory rate remains the same tau_s
        # Keep alpha_rein defaults (0.0)
        avg_tau_target_h = p_base.tau_s, # High pay full tax (zero transfer)
        avg_tau_target_l = 0.0,       # Low get transfer to make avg tax zero
        k_initial_guess = baseline.k_ss, # Start from baseline K
        solver_options = common_solver_options
    );

    # Result print-out
    println("Baseline K: ", baseline.k_ss)
    println("Scenario 1 K: ", scenario1.k_ss)
    println("Scenario 2 K: ", scenario2.k_ss)
    println("Scenario 3 K: ", scenario3.k_ss)

    # ---------------------------- # ----------------------------
    # Scenario Transition Path Simulation
    # ---------------------------- # ----------------------------

    # --- Run Transitions, Plot, and capture relevant results---
    println("\n--- Running Transitions and Plotting ---")
    
    # Scenario 1
    transition_data_s1 = run_transition_and_plot(baseline, scenario1, share_high, share_low, H_total, L_total;
        fig_path=fig_path, solver_options=tp_solver_options);

    # Scenario 2
    transition_data_s2 = run_transition_and_plot(baseline, scenario2, share_high, share_low, H_total, L_total;
        fig_path=fig_path, solver_options=tp_solver_options)
        
    # Scenario 3
    transition_data_s3 = run_transition_and_plot(baseline, scenario3, share_high, share_low, H_total, L_total;
        fig_path=fig_path, solver_options=tp_solver_options)


    println("\n--- All scenarios processed and plots saved successfully. ---")

    # ---------------------------- # ----------------------------
    # Welfare Analysis
    # ---------------------------- # ----------------------------
    println("\n--- Calculating Intergenerational Welfare ---")

    # Calculate welfare changes for all scenarios using the captured transition data
    cohort_years, welfare_h_s1, welfare_l_s1 = calculate_transition_welfare(
        baseline, 
        transition_data_s1.c_mat_h, transition_data_s1.c_mat_l, 
        baseline.p, scenario1.p 
    )
    
    cohort_years, welfare_h_s2, welfare_l_s2 = calculate_transition_welfare(
        baseline, 
        transition_data_s2.c_mat_h, transition_data_s2.c_mat_l, 
        baseline.p, scenario2.p 
    )
        
    cohort_years, welfare_h_s3, welfare_l_s3 = calculate_transition_welfare(
        baseline, 
        transition_data_s3.c_mat_h, transition_data_s3.c_mat_l, 
        baseline.p, scenario3.p 
    )

    println("Welfare calculations complete.")


    # --- Create Two Separate Plots (High-Income and Low-Income) ---

    # Plot 1: HIGH-INCOME WELFARE
    welfare_h_plot = plot(cohort_years, welfare_h_s1,
        xlabel="Cohort Birth Year",
        ylabel="Welfare Change (% Consumption Eq.)",
        linewidth=3,
        linestyle=:solid,
        color=:blue,
        legend=false,
        guidefontsize=12,
        tickfontsize=10,
        legendfontsize=10)

    # Plot 2: LOW-INCOME WELFARE
    welfare_l_plot = plot(cohort_years, welfare_l_s1,
        xlabel="Cohort Birth Year",
        ylabel="Welfare Change (% Consumption Eq.)",
        linewidth=3,
        linestyle=:solid,
        color=:red,
        legend=false,
        guidefontsize=12,
        tickfontsize=10,
        legendfontsize=10)


    # --- Add vertical line to both plots ---
    vline!(welfare_h_plot, [0], color=:black, linestyle=:dot, label="")
    vline!(welfare_l_plot, [0], color=:black, linestyle=:dot, label="")

    # Display and save the plots
    display(welfare_h_plot)
    display(welfare_l_plot)
    savefig(welfare_h_plot, joinpath(fig_path, "welfare_analysis_high_income.pdf"))
    savefig(welfare_l_plot, joinpath(fig_path, "welfare_analysis_low_income.pdf"))

    println("\nWelfare analysis plots saved to: ", fig_path)
    # 

    # ---------------------------- # ----------------------------
    # STEADY-STATE SENSITIVITY ANALYSIS (USING FULL TRANSITIONS)
    # ---------------------------- # ----------------------------
    # include("welfare_analysis.jl") # Already included at the top

    # Define the grid for the share_ls parameter
    share_ls_grid_coarse = 0.0:0.25:1.0 

    println("\n--- Starting Long-Run Welfare Sensitivity Analysis (Full Transitions) ---")
    
    # Run the main analysis function
    analyze_long_run_welfare_full_transition(
        baseline,          # Pass the solved baseline ScenarioResult object
        share_high,        # Pass the population share
        share_low,         # Pass the population share
        H_total,           # Pass total high-skilled labor supply
        L_total,           # Pass total low-skilled labor supply
        share_ls_grid_coarse; # Pass the grid to iterate over
        ss_solver_options = common_solver_options, # Pass steady-state solver options
        tp_solver_options = tp_solver_options      # Pass transition path solver options
    )

    println("\n--- Sensitivity Analysis Complete. Plotting Results ---")

    # Call the plotting function (which uses the global variables set by the analysis function)
    plot_ss_welfare_smoothed(0.005) # Adjust smoothing step as desired

    println("\n--- Long-Run Welfare Plots Saved ---")