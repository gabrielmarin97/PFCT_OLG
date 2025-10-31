# ---------------------------- # ----------------------------
#   Personalized Final Consumption Tax, Regressivity, and Intergenerational Welfare
#   Simulation Code - Transition Plots (Fully Corrected)
#   Gabriel Marin, Anahuac University
#   This Julia script uses the transition paths and plots them wrt baseline
# ---------------------------- # ----------------------------

using Plots
using Dates
using Printf # For formatting numbers in LaTeX

# --- Helper function for dynamic Y-axis limits (Corrected) ---
function calculate_centered_yaxis(y_data; buffer_factor=0.1, min_viewing_span=0.00001) 
    data_range = y_data[11:end] 
    if isempty(data_range) 
        min_val = 100.0 - min_viewing_span / 2.0; max_val = 100.0 + min_viewing_span / 2.0
    else
        min_val = minimum(data_range); max_val = maximum(data_range)
         if min_val == max_val; min_val -= min_viewing_span / 2.0; max_val += min_viewing_span / 2.0; end
    end
    
    actual_max_deviation = max(abs(max_val - 100), abs(100 - min_val))
    span_from_data = actual_max_deviation * (1.0 + buffer_factor)
    final_span = max(span_from_data, min_viewing_span / 2.0)
    ylims_calc = (100 - final_span, 100 + final_span)
    
    num_ticks_target = 5
    # Ensure total_height is always a small positive number to prevent division by zero.
    # This replaces the line that was causing the UndefVarError.
    total_height = max(ylims_calc[2] - ylims_calc[1], 1e-9) 
    
    raw_step = total_height / (num_ticks_target - 1)
    magnitude = 10.0^floor(log10(raw_step))
    
    if raw_step / magnitude < 1.5; nice_step = 1.0 * magnitude
    elseif raw_step / magnitude < 3.5; nice_step = 2.0 * magnitude
    elseif raw_step / magnitude < 7.5; nice_step = 5.0 * magnitude
    else; nice_step = 10.0 * magnitude; end
    
    if nice_step <= 0; nice_step = total_height / 4; end
    
    start_tick = floor((ylims_calc[1] - 100) / nice_step) * nice_step + 100
    end_tick = ceil((ylims_calc[2] - 100) / nice_step) * nice_step + 100
    yticks_calc = start_tick:nice_step:end_tick
    yticks_calc = filter(y -> ylims_calc[1] <= y <= ylims_calc[2], yticks_calc)
    
    if isempty(yticks_calc) || (length(yticks_calc)==1 && yticks_calc[1]!=100); yticks_calc = [100.0-nice_step/2, 100.0, 100.0+nice_step/2]; end
    if length(yticks_calc) < 3; yticks_calc = range(ylims_calc[1], ylims_calc[2], length=3); end
    
    return ylims_calc, yticks_calc
end

"""
Runs the transition path simulation for a given scenario, generates plots,
and saves them as PDF files.
"""
function run_transition_and_plot(
    baseline::ScenarioResult,
    scenario::ScenarioResult,
    share_high::Float64,
    share_low::Float64,
    H_total::Float64,
    L_total::Float64;
    fig_path::String, # Base path for figures
    solver_options::NamedTuple = (tol_k = 1e-5, tol_mc = 5e-4, max_iter = 150)
)
    println("\n--- Running Transition & Plotting for: $(scenario.label) ---")
    scenario_fig_path = joinpath(fig_path, scenario.label); mkpath(scenario_fig_path)

    # --- 1. Call Solver ---
    p_scenario = scenario.p; tau_s_scenario = p_scenario.tau_s
    alpha_rein_h_scenario = 0.0; alpha_rein_l_scenario = (occursin("Capital Transfer", scenario.label)) ? 0.05 : 0.0
    avg_tau_target_h_scenario = p_scenario.tau_s; avg_tau_target_l_scenario = (scenario.label == "Baseline") ? p_scenario.tau_s : 0.0
    start_time = now()
    transition_results = solve_transition_path(
        baseline.k_ss, scenario.k_ss, baseline.c_path_h, baseline.c_path_l,
        scenario.c_path_h, scenario.c_path_l, baseline.s_path_h, baseline.s_path_l,
        p_scenario, share_high, share_low;
        tau_s = tau_s_scenario, alpha_rein_h = alpha_rein_h_scenario,
        alpha_rein_l = alpha_rein_l_scenario, avg_tau_target_h = avg_tau_target_h_scenario,
        avg_tau_target_l = avg_tau_target_l_scenario, solver_options...
    )
    elapsed_time = now() - start_time;
    println("Transition Time for $(scenario.label): ", Dates.value(elapsed_time)/(60*1e3), " minutes")

    # --- 2. Process Results and Enforce Consistency ---
    
    # Access results by name from the NamedTuple ---
    c_mat_h_full = transition_results.C_path_h
    c_mat_l_full = transition_results.C_path_l
    s_flow_h_path_full = transition_results.s_flow_h
    s_flow_l_path_full = transition_results.s_flow_l
    T = p_scenario.T
    
    # Recalculate K path from S_flow path for guaranteed consistency
    println("Recalculating K path from savings flow to ensure consistency...")
    k_path_recalculated = zeros(T)
    k_path_recalculated[1] = baseline.k_ss 
    agg_s_flow_full = s_flow_h_path_full .+ s_flow_l_path_full
    for t in 1:(T - 1)
        investment_t = agg_s_flow_full[t]
        k_path_recalculated[t+1] = (1.0 - p_scenario.delta) * k_path_recalculated[t] + investment_t
    end

    # Recalculate factor prices using the new, consistent K path
    r_path_recalculated = zeros(T); wh_path_recalculated = zeros(T); wl_path_recalculated = zeros(T)
    for t in 1:T
        r_path_recalculated[t] = ret(k_path_recalculated[t], H_total, L_total, p_scenario) - p_scenario.delta
        wh, wl = wages(k_path_recalculated[t], H_total, L_total, p_scenario)
        wh_path_recalculated[t] = wh
        wl_path_recalculated[t] = wl
    end

    # Calculate Government Revenue Paths ---
    revenue_h_full = [p_scenario.tau_s * sum(c_mat_h_full[:, t]) for t in 1:T]
    revenue_l_full = [p_scenario.tau_s * sum(c_mat_l_full[:, t]) for t in 1:T]
    agg_revenue_full = revenue_h_full .+ revenue_l_full

    # Define Plotting Window and Sliced Variables ---
    T_plot = 40; T_pre = 10
    x_axis = collect(-T_pre:(T_plot - 1))
    x_tick_positions = -10:5:T_plot; x_tick_labels = string.(x_tick_positions); x_lims_manual = (-10, T_plot)
    
    # Use recalculated paths and simplify construction ---
    k_path_plot = vcat(fill(baseline.k_ss, T_pre), k_path_recalculated[1:T_plot])
    s_flow_h_path_plot = vcat(fill(baseline.s_flow_h, T_pre), s_flow_h_path_full[1:T_plot])
    s_flow_l_path_plot = vcat(fill(baseline.s_flow_l, T_pre), s_flow_l_path_full[1:T_plot])
    agg_s_flow_path_plot = s_flow_h_path_plot .+ s_flow_l_path_plot # Cleaned up
    
    agg_c_h_path_plot = vcat(fill(sum(baseline.c_path_h), T_pre), [sum(c_mat_h_full[:, t]) for t in 1:T_plot])
    agg_c_l_path_plot = vcat(fill(sum(baseline.c_path_l), T_pre), [sum(c_mat_l_full[:, t]) for t in 1:T_plot])
    
    r_path_plot = vcat(fill(baseline.r_ss, T_pre), r_path_recalculated[1:T_plot])
    wh_path_plot = vcat(fill(baseline.wh_ss, T_pre), wh_path_recalculated[1:T_plot])
    wl_path_plot = vcat(fill(baseline.wl_ss, T_pre), wl_path_recalculated[1:T_plot])
    
    # Prepare Revenue Data for Plotting ---
    baseline_revenue_h = baseline.p.tau_s * sum(baseline.c_path_h)
    baseline_revenue_l = baseline.p.tau_s * sum(baseline.c_path_l)
    baseline_revenue_total = baseline_revenue_h + baseline_revenue_l
    
    revenue_h_plot = vcat(fill(baseline_revenue_h, T_pre), revenue_h_full[1:T_plot])
    revenue_l_plot = vcat(fill(baseline_revenue_l, T_pre), revenue_l_full[1:T_plot])
    agg_revenue_plot = vcat(fill(baseline_revenue_total, T_pre), agg_revenue_full[1:T_plot])

    # Generate and Save Plots ---

    # Plot (a): Savings Flow
    y_data_high_plot = (s_flow_h_path_plot / baseline.s_flow_h) * 100
    y_data_low_plot = (s_flow_l_path_plot / baseline.s_flow_l) * 100
    ylims_sflow, yticks_sflow = calculate_centered_yaxis(vcat(y_data_high_plot, y_data_low_plot)) 

    savings_flow_plot = plot(x_axis, y_data_high_plot,
        xlabel="Years after policy change", ylabel="Indexed Value (Baseline = 100)",
        label="High-Income", legend=:bottomright, guidefontsize=12, legendfontsize=10, tickfontsize=10,
        linewidth=2.5, ylims=ylims_sflow, yticks=yticks_sflow,
        xticks=(x_tick_positions, x_tick_labels), xlims=x_lims_manual) 
    plot!(savings_flow_plot, x_axis, y_data_low_plot, label="Low-Income", linewidth=2.5, linestyle=:dot)
    vline!(savings_flow_plot, [0], linestyle=:dash, color=:black, linewidth=1.5, label="")
    savefig(savings_flow_plot, joinpath(scenario_fig_path, "savings_flow.pdf"))

    # Plot (b): Capital Stock vs. Savings Flow
    y_data_capital_plot = (k_path_plot / baseline.k_ss) * 100
    y_data_total_plot = (agg_s_flow_path_plot / (baseline.s_flow_h + baseline.s_flow_l)) * 100
    combined_y_data = vcat(y_data_capital_plot, y_data_total_plot)
    ylims_k, yticks_k = calculate_centered_yaxis(combined_y_data)

    capital_stock_plot = plot(x_axis, y_data_capital_plot,
        xlabel="Years after policy change", ylabel="Indexed Value (Baseline = 100)",
        label="Capital Stock", legend=:bottomright, guidefontsize=12, legendfontsize=10, tickfontsize=10,
        linewidth=2.5, ylims=ylims_k, yticks=yticks_k,
        xticks=(x_tick_positions, x_tick_labels), xlims=x_lims_manual)
    plot!(capital_stock_plot, x_axis, y_data_total_plot, label="Total Savings Flow", linewidth=2.5, linestyle=:dot)
    vline!(capital_stock_plot, [0], linestyle=:dash, color=:black, linewidth=1.5, label="")
    savefig(capital_stock_plot, joinpath(scenario_fig_path, "capital_stock.pdf"))

    # Factor Prices
    y_data_wh_plot = (wh_path_plot / baseline.wh_ss) * 100
    y_data_r_plot = (r_path_plot / baseline.r_ss) * 100
    ylims_fp, yticks_fp = calculate_centered_yaxis(vcat(y_data_wh_plot, y_data_r_plot))

    factor_prices_plot = plot(x_axis, y_data_wh_plot,
        xlabel="Years after policy change", ylabel="Indexed Value (Baseline = 100)",
        label = "Wages", legend=:bottomright, guidefontsize=12, legendfontsize=10, tickfontsize=10,
        linewidth=2.5, ylims=ylims_fp, yticks=yticks_fp,
        xticks=(x_tick_positions, x_tick_labels), xlims=x_lims_manual) 
    plot!(factor_prices_plot, x_axis, y_data_r_plot, label = "Returns", linewidth = 2.5, linestyle=:dot)
    vline!(factor_prices_plot, [0], linestyle=:dash, color=:black, linewidth=1.5, label="")
    savefig(factor_prices_plot, joinpath(scenario_fig_path, "factor_prices.pdf"))

    # Consumption
    y_data_ch_plot = (agg_c_h_path_plot / sum(baseline.c_path_h)) * 100
    y_data_cl_plot = (agg_c_l_path_plot / sum(baseline.c_path_l)) * 100
    ylims_c, yticks_c = calculate_centered_yaxis(vcat(y_data_ch_plot, y_data_cl_plot), buffer_factor=0.05)

    cons_plot = plot(x_axis, y_data_ch_plot,
        xlabel="Years after policy change", ylabel="Indexed Value (Baseline = 100)",
        label="High-Income", legend=:bottomright, guidefontsize=12, legendfontsize=10, tickfontsize=10,
        linewidth=2.5, ylims=ylims_c, yticks=yticks_c,
        xticks=(x_tick_positions, x_tick_labels), xlims=x_lims_manual) 
    plot!(cons_plot, x_axis, y_data_cl_plot, label="Low-Income", linewidth=2.5, linestyle=:dot)
    vline!(cons_plot, [0], linestyle=:dash, color=:black, linewidth=1.5, label="")
    savefig(cons_plot, joinpath(scenario_fig_path, "consumption.pdf"))

    #GOVERNMENT REVENUE BY GROUP (INDEXED TO YEAR 0)

    # Define the new baseline: the revenue value in the first period of the policy change (Year 0)
    # The index T_pre + 1 corresponds to the first element of the simulation data in the _plot array.
    new_baseline_revenue_h = revenue_h_plot[T_pre + 1]
    new_baseline_revenue_l = revenue_l_plot[T_pre + 1]

    # Index ONLY the post-policy data to the Year 0 baseline.
    post_policy_rev_h_indexed = (revenue_h_plot[(T_pre + 1):end] / new_baseline_revenue_h) * 100
    post_policy_rev_l_indexed = (revenue_l_plot[(T_pre + 1):end] / new_baseline_revenue_l) * 100

    # Create the final plotting vectors by combining a flat pre-policy line at 100
    # with the newly indexed post-policy data.
    y_data_rev_h_plot = vcat(fill(100.0, T_pre), post_policy_rev_h_indexed)
    y_data_rev_l_plot = vcat(fill(100.0, T_pre), post_policy_rev_l_indexed)
    
    # Set y-axis limits based on the combined range of both data series
    # The y-axis helper function correctly ignores the first 10 pre-policy periods.
    ylims_rev, yticks_rev = calculate_centered_yaxis(vcat(y_data_rev_h_plot, y_data_rev_l_plot))

    # Create the plot with the High-Income line
    revenue_plot = plot(x_axis, y_data_rev_h_plot,
        xlabel="Years after policy change",
        ylabel="Indexed Value (Year 0 = 100)",
        label="High-Income",
        legend=:bottomright,
        guidefontsize=12, legendfontsize=10, tickfontsize=10,
        linewidth=2.5,
        ylims=ylims_rev, yticks=yticks_rev,
        xticks=(x_tick_positions, x_tick_labels), xlims=x_lims_manual
    )

    # Add the Low-Income line to the plot
    plot!(revenue_plot, x_axis, y_data_rev_l_plot,
        label="Low-Income",
        linewidth=2.5,
        linestyle=:dot
    )

    # Add the vertical line at the policy change
    vline!(revenue_plot, [0], linestyle=:dash, color=:black, linewidth=1.5, label="")

    # Save the new plot with a descriptive name
    savefig(revenue_plot, joinpath(scenario_fig_path, "government_revenue.pdf"))

    # GOVERNMENT REVENUE COMPOSITION (STACKED BAR) ---
    bar_x_axis = 0:(T_plot - 1)
    # Get the revenue data for the bar chart periods
    revenue_h_bars = revenue_h_plot[T_pre+1:end]
    revenue_l_bars = revenue_l_plot[T_pre+1:end]
    total_revenue_bars = revenue_h_bars .+ revenue_l_bars
    
    # Convert to shares (percentages)
    share_h = (revenue_h_bars ./ total_revenue_bars) .* 100
    share_l = (revenue_l_bars ./ total_revenue_bars) .* 100
    share_data = hcat(share_h, share_l) # Matrix for plotting

    composition_plot = bar(bar_x_axis, share_data,
        seriestype=:bar,
        stacked=true,
        label=["High-Income" "Low-Income"],
        xlabel="Years after policy change", 
        ylabel="Share of Total Revenue (%)",
        title="(f) Revenue Composition (Share)", 
        legend=:topright, guidefontsize=12, legendfontsize=10, tickfontsize=10,
        bar_width=0.8,
        ylims=(0, 100),              
        yticks=0:20:100,             
        xticks=(0:5:T_plot, string.(0:5:T_plot)), 
        xlims=(-1, T_plot)
    )
    savefig(composition_plot, joinpath(scenario_fig_path, "revenue_composition.pdf"))


    println("--- All plots saved as PDF for scenario: $(scenario.label) ---")
    
    # Return a named tuple with the final, consistent paths for further analysis
    return (c_mat_h = c_mat_h_full, c_mat_l = c_mat_l_full, k_path = k_path_recalculated,
            s_flow_l = s_flow_l_path_full, s_flow_h = s_flow_h_path_full,
            r_path = r_path_recalculated, wh_path = wh_path_recalculated, wl_path = wl_path_recalculated,
            revenue_h = revenue_h_full, revenue_l = revenue_l_full) # Added revenue to return
end