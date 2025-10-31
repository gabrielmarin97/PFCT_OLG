# ---------------------------- # ----------------------------
#   Personalized Final Consumption Tax, Regressivity, and Intergenerational Welfare
#   Simulation Code - SS Scenario Solver
#   Gabriel Marin, Anahuac University
#   This Julia script computes steady-states for each scenario
# ---------------------------- # ----------------------------


## Compile everything in a function
# Assuming create_params, solve_for_epsilon, implied_K, solve_steady_state,
# wages, ret, production, child_endowments, build_baseline_table are defined elsewhere.

struct ScenarioResult
    label::String
    p::Params
    k_ss::Float64
    wh_ss::Float64
    wl_ss::Float64
    r_ss::Float64
    c_path_h::Vector{Float64}
    c_path_l::Vector{Float64}
    s_path_h::Vector{Float64}
    s_path_l::Vector{Float64}
    s_flow_h::Float64
    s_flow_l::Float64
    s_flow_total::Float64
    c_total::Float64
    g::Float64
    t::Float64
    y::Float64
    results_raw::NamedTuple # Store the raw output from solve_steady_state if needed
end

function setup_and_solve_scenario(
    p_base::Params,
    share_high::Float64,
    implied_eps::Float64;
    scenario_label::String,
    share_ls_override::Float64 = 1.0, # Default to lump-sum
    tau_s_override::Union{Nothing, Float64} = nothing, # Allow overriding tau_s
    alpha_rein_h::Float64 = 0.0,
    alpha_rein_l::Float64 = 0.0,
    avg_tau_target_h::Union{Nothing, Float64} = nothing, # If nothing, use tau_s
    avg_tau_target_l::Union{Nothing, Float64} = nothing, # If nothing, use tau_s
    k_initial_guess::Float64 = 52.0, # Default initial guess
    solver_options::NamedTuple = (omega=0.01, max_iter=15000, tol=1e-7, tol_mc=1e-5) # Pass solver options
)
    println("\n--- Setting up and solving scenario: $scenario_label ---")

    # --- 1. Setup Scenario Parameters ---
    S = p_base.cohorts
    n_adults = S - 2
    share_low = 1.0 - share_high
    H_total = share_high * n_adults
    L_total = share_low * n_adults

    # Create scenario-specific parameter struct
    # Use override values if provided, otherwise stick to base parameters
    current_tau_s = isnothing(tau_s_override) ? p_base.tau_s : tau_s_override
    p = create_params(p_base; # Assumes create_params can take keyword args to override
                      share_ls = share_ls_override,
                      epsilon = implied_eps,
                      tau_s = current_tau_s,
                      # Add other potential overrides here if needed
                      )

    # Determine avg tax targets (default to current tau_s if not specified)
    final_avg_tau_target_h = isnothing(avg_tau_target_h) ? current_tau_s : avg_tau_target_h
    final_avg_tau_target_l = isnothing(avg_tau_target_l) ? current_tau_s : avg_tau_target_l

    # --- 2. Solve Steady State ---
    # Call steady-state subroutine (make sure it's included/available)
    # include("steady_state.jl") # Usually included only once at the top

    results = solve_steady_state(p,
                                 k_initial=k_initial_guess,
                                 tau_s=current_tau_s, # Pass the actual tau_s being used
                                 alpha_rein_h=alpha_rein_h, # Pass specific alpha_rein
                                 alpha_rein_l=alpha_rein_l,
                                 avg_tau_target_h=final_avg_tau_target_h,
                                 avg_tau_target_l=final_avg_tau_target_l;
                                 # Pass solver options using splatting
                                 solver_options...
                                 )

    # --- 3. Calculate Derived Variables ---
    k_ss = results.K_ss

    # Factor Prices
    wh_ss, wl_ss = wages(k_ss, H_total, L_total, p)
    mpk_ss = ret(k_ss, H_total, L_total, p) # Get MPK
    r_ss = mpk_ss - p.delta          # Net return

    s_path_h = results.s_path_h
    s_path_l = results.s_path_l
    c_path_h = results.c_path_h
    c_path_l = results.c_path_l

    # Aggregate Consumption (Cross-section sum)
    c_h_agg = sum(c_path_h)
    c_l_agg = sum(c_path_l)
    c_total = share_high * c_h_agg + share_low * c_l_agg

    # Aggregate Savings Stock (needed for flows)
    s_stock_h = share_high * sum(s_path_h)
    s_stock_l = share_low * sum(s_path_l)
    # s_stock_total = s_stock_h + s_stock_l # Should equal k_ss

    # Aggregate Savings Flow (using delta * K_stock formulation)
    s_flow_h = p.delta * s_stock_h
    s_flow_l = p.delta * s_stock_l
    s_flow_total = p.delta * k_ss # Aggregate flow = Total Investment

    # Government Spending
    # Important: Need the actual total transfers from the solver results
    # Assuming solve_steady_state returns total_transfers_h and total_transfers_l aggregates
    # Modify solve_steady_state if it doesn't return these.
    t = results.transfers # Fetch aggregate transfers
    g = share_high * current_tau_s * c_h_agg + share_low * current_tau_s * c_l_agg - t

    # Output
    y = production(k_ss, H_total, L_total, p)[1]

    println("--- Scenario $scenario_label solved. K_ss = $k_ss ---")

    # --- 4. Return Structured Result ---
    return ScenarioResult(
        scenario_label, p, k_ss, wh_ss, wl_ss, r_ss,
        c_path_h, c_path_l, s_path_h, s_path_l,
        s_flow_h, s_flow_l, s_flow_total,
        c_total, t, g, y, results # Store raw results too
    )
end




# Data Map with relevant data from relevant sources
data_map = Dict(
        "C/Y" => 0.79,
        "I/Y" => 0.21,
        "Aggregate saving rate (S/Y)" => 0.23,
        "K/Y" => 2.65,
        "Wage ratio (\$w_h/w_l\$)" => 3.90, 
        "High: per-period saving rate" => 0.23,
        "Low: per-period saving rate" => -0.40,
        "High: lifetime saving rate" => 0.30,
        "Low: lifetime saving rate" => 0.03
)


"""
build_baseline_table(results, k_ss, Y, p; share_high, share_low)

Builds a DataFrame and prints a pretty table with macro and household steady-state
ratios and levels. Returns the DataFrame.

Assumptions / notes:
- results.c_path_h, results.c_path_l are S-length vectors used previously in the steady-state solver
  (they sum consumption across cohorts/ages as used inside solve_steady_state).
- results.s_path_h, results.s_path_l are S-length savings vectors per type (same convention).
- results.transfers is the aggregate total_transfers_agg returned by the solver (aggregate across
  population weights used in the Gauss-Seidel routine).
- I_total (steady-state gross investment) is computed as δ * K_ss (matching your solver's I_required_ss).
- Population normalization: we report 'per-cohort average' and 'per-adult' measures using p.cohorts.
"""
function build_baseline_table(results::ScenarioResult;
                              k_ss::Float64,
                              Y::Float64,
                              p,
                              share_high::Float64,
                              share_low::Float64)

    S = p.cohorts
    n_adults = S - 2

    # --- Recover paths returned by your solver ---
    c_path_h = results.c_path_h
    c_path_l = results.c_path_l
    s_path_h = results.s_path_h
    s_path_l = results.s_path_l
    total_transfers_agg = results.t # as returned by your solve_steady_state

    # --- Aggregate sums consistent with solve_steady_state ---
    C_h_agg = sum(c_path_h)     # sum across cohorts for high-type (as computed in solver)
    C_l_agg = sum(c_path_l)
    S_h_agg = sum(s_path_h)
    S_l_agg = sum(s_path_l)

    # Weighted aggregates (matching how you computed them in the solver)
    C_total = share_high * C_h_agg + share_low * C_l_agg
    S_private_total = share_high * S_h_agg + share_low * S_l_agg

    # Total government transfers (aggregate, as used in budget)
    transfers = total_transfers_agg    # this is the aggregate transfer amount used in solver

    # Government wasteful spending G (same formula used in steady_state)
    G_total = share_high * p.tau_s * C_h_agg + share_low * p.tau_s * C_l_agg - transfers

    # Total investment
    I_total = p.delta * k_ss       # matches I_required_ss in solver

    # Sanity check: market clearing uses = C_total + I_total + G_total  (may include small numerical error)
    uses = C_total + I_total + G_total
    mc_error = Y == 0 ? NaN : (Y - uses) / (abs(Y) + 1e-12)

    # --- Ratios ---
    CY = C_total / Y
    IY = I_total / Y
    GY = G_total / Y
    TRANS_Y = transfers / Y

    # Private investment share (diagnostic)
    I_private_Y = S_private_total / Y   # since private savings = private contribution to K

    # Per-capita / per-cohort measures (choose interpretation that matches your paper)
    # Here I report per-cohort average (total divided by number of cohorts S) and per-adult (approx)
    pop_total = S   # simple population measure used internally in solver (cohorts count)
    per_cohort_C = C_total / pop_total
    per_cohort_I = I_total / pop_total
    per_adult_C = C_total / n_adults   # approximate per working-age adult (useful diagnostic)

    # Household-specific summary stats: average consumption and savings (by cohort-sum)
    avg_c_high = C_h_agg          # sum of lifetime consumption for representative high-type cohort
    avg_c_low  = C_l_agg
    avg_s_high = S_h_agg
    avg_s_low  = S_l_agg

    # If you prefer "per-period" averages for the cohort vectors (e.g., average across ages):
    mean_c_high_period = mean(c_path_h)
    mean_c_low_period  = mean(c_path_l)
    mean_s_high_period = mean(s_path_h)
    mean_s_low_period  = mean(s_path_l)

    # --- Build DataFrame ---
    rows = [
        ("Steady-state K (model units)", k_ss),
        ("Output Y (model units)", Y),
        ("C (aggregate)", C_total),
        ("I (total, gross)", I_total),
        ("G (wasteful government)", G_total),
        ("Transfers (aggregate)", transfers),
        ("Private savings (aggregate)", S_private_total),
        ("Market-clearing error (rel)", mc_error),
        ("C/Y", CY),
        ("I/Y", IY),
        ("G/Y", GY),
        ("Transfers/Y", TRANS_Y),
        ("K/Y ", I_private_Y),
        ("Per-cohort C (avg across cohorts)", per_cohort_C),
        ("Per-adult C (approx)", per_adult_C),
        ("High-type: sum lifetime C (cohort)", avg_c_high),
        ("Low-type:  sum lifetime C (cohort)", avg_c_low),
        ("High-type: mean per-period c (cohort)", mean_c_high_period),
        ("Low-type:  mean per-period c (cohort)", mean_c_low_period),
        ("High-type: sum lifetime s (cohort)", avg_s_high),
        ("Low-type:  sum lifetime s (cohort)", avg_s_low),
        ("High-type: mean per-period s (cohort)", mean_s_high_period),
        ("Low-type:  mean per-period s (cohort)", mean_s_low_period)
    ]

    df = DataFrame(Variable = [r[1] for r in rows], Value = [r[2] for r in rows])

    # Format numeric printing a bit for pretty table
    pretty_print = deepcopy(df)
    pretty_print.Value = round.(pretty_print.Value, digits=4)

    println("\n=== Baseline steady-state summary ===")
    pretty_table(pretty_print, alignment = :l)

    return df
end


"""
write_baseline_latex(results, k_ss, Y, p;
                             share_high, share_low,
                             filepath, caption, label,
                             data_map)

Write a two-column LaTeX (booktabs) table with Model vs Data columns.

Arguments:
- results: named tuple returned by solve_steady_state (contains c_path_h, c_path_l, s_path_h, s_path_l, transfers)
- k_ss, Y, p : model outputs / params (as before)
- share_high/share_low : population shares
- filepath : path to write .tex file
- caption : LaTeX caption string
- label : LaTeX label (without backslash)
- data_map : Dict{String,Real} or NamedTuple mapping the same statistic keys to data values (in decimals, e.g. 0.72 for 72%)

The table includes:
  C/Y, I/Y, G/Y, Transfers/Y, Aggregate saving rate S/Y,
  High/Low per-period saving rate, High/Low lifetime saving rate.

If an entry is missing in data_map, the Data column shows `--`.
All numeric entries are formatted as percentages with 3 decimals.
"""

function write_baseline_latex(results::ScenarioResult,
                              k_ss::Float64,
                              Y::Float64,
                              p;
                              share_high::Float64,
                              share_low::Float64,
                              filepath::AbstractString = "baseline_ratios_threecols.tex",
                              caption::AbstractString = "Baseline steady-state ratios and household saving rates (Model vs Data).",
                              label::AbstractString = "tab:baseline_ratios",
                              data_map = Dict{String,Real}(),
                              source_map = Dict{String,String}())

    # --- unpack model results ---
    S = p.cohorts
    n_adults = S - 2

    c_path_h = results.c_path_h
    c_path_l = results.c_path_l
    s_path_h = results.s_path_h
    s_path_l = results.s_path_l
    transfers = results.t

    # aggregates consistent with solver
    C_h_agg = sum(c_path_h); C_l_agg = sum(c_path_l)
    S_h_agg = sum(s_path_h); S_l_agg = sum(s_path_l)

    C_total = share_high * C_h_agg + share_low * C_l_agg
    S_private_total = share_high * S_h_agg + share_low * S_l_agg

    G_total = share_high * p.tau_s * C_h_agg + share_low * p.tau_s * C_l_agg - transfers
    I_total = p.delta * k_ss

    # --- compute model ratios ---
    CY = C_total / Y
    IY = I_total / Y
    K_Y_diag = S_private_total / Y   #
    S_over_Y = K_Y_diag

    # household saving rates
    mean_c_h = mean(c_path_h); mean_c_l = mean(c_path_l)
    mean_s_h = mean(s_path_h); mean_s_l = mean(s_path_l)
    perperiod_save_high = mean_s_h / (mean_s_h + mean_c_h + 1e-12)
    perperiod_save_low  = mean_s_l / (mean_s_l + mean_c_l + 1e-12)
    lifetime_save_high = S_h_agg / (S_h_agg + C_h_agg + 1e-12)
    lifetime_save_low  = S_l_agg / (S_l_agg + C_l_agg + 1e-12)
    
    # wage ratio
    w_h, w_l = wages(k_ss, share_high, share_low, p)
    wage_ratio = w_h / w_l

    # mapping of display name -> model value (keep order you want)
    rows = [
        ("C/Y", CY),
        ("I/Y", IY),
        ("K/Y", K_Y_diag),
        ("Wage ratio (\$w_h/w_l\$)", wage_ratio)]
        #("High: per-period saving rate", perperiod_save_high),
        #("Low: per-period saving rate", perperiod_save_low),
        #("High: lifetime saving rate", lifetime_save_high),
        #("Low: lifetime saving rate", lifetime_save_low)
    #]

    # --- default source map (used when user doesn't supply one) ---
    default_sources = Dict(
        "C/Y" => "\\cite{bea_nipa_2025}",
        "I/Y" => "\\cite{bea_nipa_2025}",
        "K/Y" => "\\cite{fred_data_2025}",
        "Wage ratio (\$w_h/w_l\$)" => "\\cite{autor2023unexpected}")
    #    "High: per-period saving rate" => "\\cite{dynan2004}",
    #    "Low: per-period saving rate" => "\\cite{dynan2004}",
    #    "High: lifetime saving rate" => "\\cite{dynan2004}",
    #    "Low: lifetime saving rate" => "\\cite{dynan2004}"
    #)

    # helper: format numeric to percent string with % sign (two decimals)
    fmt_pct(x) = @sprintf("%.2f", x)

    # helper: get data_map value if present (data_map keys expected to match the left strings)
    function get_data_str(key)
        if isa(data_map, Dict)
            if haskey(data_map, key)
                val = float(data_map[key])
                return fmt_pct(val)
            else
                return "--"
            end
        else
            # try NamedTuple access (or anything with getfield)
            try
                val = getfield(data_map, Symbol(replace(key, " "=>"_")))
                return fmt_pct(float(val))
            catch
                return "--"
            end
        end
    end

    # helper: get source string from source_map or defaults (use verbatim)
    function get_source_str(key)
        if isa(source_map, Dict)
            if haskey(source_map, key)
                return string(source_map[key])
            else
                return get(default_sources, key, "--")
            end
        else
            # try NamedTuple access
            try
                val = getfield(source_map, Symbol(replace(key, " "=>"_")))
                return string(val)
            catch
                return get(default_sources, key, "--")
            end
        end
    end

    # --- write LaTeX table (threeparttable with three columns Model/Data/Source) ---
    open(filepath, "w") do io
        println(io, "% Table generated on $(Dates.now()) by write_baseline_latex (three-column version)")
        println(io, "\\begin{table}[t]")
        println(io, "\\centering")
        println(io, "\\caption{" * caption * "}")
        println(io, "\\begin{threeparttable}")
        println(io, "\\small")
        # tabular: left text, two numeric columns right, and rightmost source text
        println(io, "\\begin{tabular}{@{}l r r l@{}}")
        println(io, "\\toprule")
        println(io, "Statistic & Model & Data & Source \\\\")
        println(io, "\\midrule")
        for (name, modelval) in rows
            mstr = fmt_pct(max(modelval, -1e-12))   # clamp small negative noise
            dstr = get_data_str(name)
            sstr = get_source_str(name)
            # note: rpad is only for readability in the generated .tex; LaTeX treats whitespace flexibly
            println(io, "$(rpad(name,40)) & \\hspace{6pt} $mstr & \\hspace{6pt} $dstr & \\hspace{6pt} $(sstr) \\\\")
        end
        println(io, "\\midrule")
        println(io, "\\end{tabular}")

        # --- second tablenotes block: source (optional summary) ---
        println(io, "\\begin{tablenotes}[Source]")
        println(io, "\\footnotesize")
        println(io, "\\item Note: Saving rates are shown in ratio form.")
        println(io, "\\item Source: Authors' elaboration.")
        println(io, "\\end{tablenotes}")

        # --- close threeparttable and table ---
        println(io, "\\end{threeparttable}")
        println(io, "\\label{" * label * "}")
        println(io, "\\end{table}")
    end

    return filepath
end

