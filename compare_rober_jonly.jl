using DiffEqFlux
using OrdinaryDiffEq
using Flux
using PyPlot
using ForwardDiff
using LinearAlgebra
using Random
using Statistics
using Printf
using BSON: @save
using Flux.Optimise: update!
using Flux.Losses: mae

# ==========================================================
# Utility functions
# ==========================================================
function ensure_dir(path::String)
    isdir(path) || mkpath(path)
end

function trapz_irregular(t, y)
    s = zero(eltype(y))
    for i in 1:length(t)-1
        dt = t[i+1] - t[i]
        s += 0.5 * dt * (y[i] + y[i+1])
    end
    return s
end

function get_nfe(sol)
    return sol.destats.nf
end

function get_step_count(sol)
    ds = sol.destats
    nacc = hasproperty(ds, :naccept) ? getproperty(ds, :naccept) : 0
    nrej = hasproperty(ds, :nreject) ? getproperty(ds, :nreject) : 0
    return nacc + nrej
end

# ==========================================================
# True ROBER system
# ==========================================================
function rober!(du, u, k, t)
    y1, y2, y3 = u
    k1, k2, k3 = k
    du[1] = -k1 * y1 + k3 * y2 * y3
    du[2] =  k1 * y1 - k3 * y2 * y3 - k2 * y2^2
    du[3] =  k2 * y2^2
    return nothing
end

# ==========================================================
# Plot helpers
# ==========================================================
function save_pred_plot(tsteps, truth, pred, filepath; title_text="Prediction vs Truth")
    fig, axs = subplots(3, 1, figsize=(8, 10))

    for i in 1:3
        ax = axs[i]
        ax.plot(tsteps, truth[i, :], label="truth", linewidth=2.0)
        ax.plot(tsteps, pred[i, :], label="prediction", linewidth=2.0)
        ax.set_xscale("log")
        ax.set_xlabel("Time")
        ax.set_ylabel("y$i")
        ax.grid(true, alpha=0.3)
        if i == 1
            ax.legend(loc="best")
            ax.set_title(title_text)
        end
    end

    fig.tight_layout()
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    close(fig)
end

function save_loss_grad_plot(list_loss, list_grad, filepath)
    fig, axs = subplots(1, 2, figsize=(11, 4))

    axs[1].plot(1:length(list_loss), list_loss, linewidth=2.0, label="loss")
    axs[1].set_yscale("log")
    axs[1].set_xlabel("Epoch")
    axs[1].set_ylabel("Loss")
    axs[1].set_title("Loss")
    axs[1].grid(true, alpha=0.3)
    axs[1].legend(loc="best")

    axs[2].plot(1:length(list_grad), list_grad, linewidth=2.0, label="grad norm")
    axs[2].set_yscale("log")
    axs[2].set_xlabel("Epoch")
    axs[2].set_ylabel("Gradient Norm")
    axs[2].set_title("Gradient Norm")
    axs[2].grid(true, alpha=0.3)
    axs[2].legend(loc="best")

    fig.tight_layout()
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    close(fig)
end

# ==========================================================
# Build and train one experiment
# ==========================================================
function make_experiment(;
    λK=0.0,
    λJ=0.0,
    run_name="baseline",
    n_epoch=50000,
    ntotal=50,
    batch_size=50,
    n_plot=200,
    lr=0.005,
    patience=500,
    min_delta=1e-8,
    warmup_epochs=500,
    stop_metric=:full_data_loss   # :full_data_loss recommended
)
    dir = @__DIR__
    outdir = joinpath(dir, "results", run_name)
    figdir = joinpath(dir, "figs", run_name)
    ensure_dir(outdir)
    ensure_dir(figdir)

    # ------------------------------------------------------
    # Settings
    # ------------------------------------------------------
    lb = 1e-6
    reltol = 1e-6

    u0 = Float64[1.0, 0.0, 0.0]
    k  = Float64[0.04, 3e7, 1e4]

    tspan = (0.0, 1e5)
    t_end = tspan[2]
    tsteps = collect(10 .^ range(-5, log10(tspan[2]), length=ntotal))

    opt = ADAMW(lr, (0.9, 0.999), 1e-6)
    ode_solver = AutoTsit5(Rosenbrock23(autodiff=false))

    # ------------------------------------------------------
    # True ROBER trajectory
    # ------------------------------------------------------
    prob_rober = ODEProblem(rober!, u0, tspan, k)
    sol_rober = solve(prob_rober, ode_solver; saveat=tsteps, abstol=1e-8, reltol=1e-8)
    normdata = Array(sol_rober)

    yscale = maximum(normdata, dims=2)
    yscale_ = vec(yscale[:, 1])

    # ------------------------------------------------------
    # Neural ODE model
    # ------------------------------------------------------
    i_slow = [1, 2, 3]
    nslow = length(i_slow)
    node = 5

    dudt2 = Chain(
        Dense(nslow, node, gelu),
        Dense(node, node, gelu),
        Dense(node, node, gelu),
        Dense(node, node, gelu),
        Dense(node, node, gelu),
        Dense(node, node, gelu),
        Dense(node, nslow)
    )

    dudt2 = Flux.f64(dudt2)
    p, re = Flux.destructure(dudt2)

    function rhs(u, p)
        nn = re(p)
        return nn(u) .* yscale_ ./ t_end
    end

    function dudt!(du, u, p, t)
        du .= rhs(u, p)
        return nothing
    end

    prob = ODEProblem(dudt!, u0[i_slow], tspan)

    # ------------------------------------------------------
    # Solve model trajectory
    # ------------------------------------------------------
    function solve_pred(p, sample::Int)
        sample = min(sample, ntotal)
        ts = tsteps[1:sample]

        _prob = remake(prob, p=p, tspan=(0.0, ts[end]))
        sol = solve(
            _prob,
            ode_solver;
            saveat=ts,
            abstol=lb,
            reltol=reltol
        )

        pred = Array(sol)
        nfe = get_nfe(sol)
        step_count = get_step_count(sol)

        return pred, nfe, step_count
    end

    # ------------------------------------------------------
    # Regularization terms
    # ------------------------------------------------------
    function reg_terms(p, pred, ts)
        kinetic_vals = zeros(eltype(pred), length(ts))
        jac_vals = zeros(eltype(pred), length(ts))

        for i in eachindex(ts)
            u = pred[:, i]

            fu = rhs(u, p)
            kinetic_vals[i] = sum(abs2, fu)

            Ju = ForwardDiff.jacobian(x -> rhs(x, p), u)
            jac_vals[i] = sum(abs2, Ju)
        end

        kinetic_reg = trapz_irregular(ts, kinetic_vals) / ts[end]
        jac_reg     = trapz_irregular(ts, jac_vals) / ts[end]

        return kinetic_reg, jac_reg
    end

    # ------------------------------------------------------
    # Loss
    # ------------------------------------------------------
    function loss_parts(p, sample::Int=ntotal)
        sample = min(sample, ntotal)

        pred, nfe, step_count = solve_pred(p, sample)
        ts = tsteps[1:sample]

        data_loss = mae(
            pred ./ yscale,
            normdata[i_slow, 1:size(pred, 2)] ./ yscale
        )

        kinetic_reg, jac_reg = reg_terms(p, pred, ts)

        total_loss = data_loss + λK * kinetic_reg + λJ * jac_reg

        return total_loss, data_loss, kinetic_reg, jac_reg, nfe, step_count, pred
    end

    # ------------------------------------------------------
    # Evaluation on full trajectory
    # ------------------------------------------------------
    function eval_full(p)
        total_loss, data_loss, kinetic_reg, jac_reg, nfe, step_count, pred = loss_parts(p, ntotal)

        truth = normdata[i_slow, :]
        abs_err = abs.(pred .- truth)
        rel_err = abs_err ./ (abs.(truth) .+ 1e-12)

        mae_full = mean(abs_err)
        mse_full = mean((pred .- truth).^2)

        return Dict(
            "pred" => pred,
            "truth" => truth,
            "total_loss" => total_loss,
            "data_loss" => data_loss,
            "kinetic_reg" => kinetic_reg,
            "jac_reg" => jac_reg,
            "nfe" => nfe,
            "step_count" => step_count,
            "mae_full" => mae_full,
            "mse_full" => mse_full,
            "abs_err" => abs_err,
            "rel_err" => rel_err
        )
    end

    # ------------------------------------------------------
    # Logging
    # ------------------------------------------------------
    list_epoch          = Int[]
    list_total_loss     = Float64[]
    list_data_loss      = Float64[]
    list_kreg           = Float64[]
    list_jreg           = Float64[]
    list_grad           = Float64[]
    list_nfe            = Int[]
    list_steps          = Int[]
    list_time           = Float64[]
    list_full_total     = Float64[]
    list_full_data      = Float64[]
    list_full_kreg      = Float64[]
    list_full_jreg      = Float64[]
    list_full_nfe       = Int[]
    list_full_steps     = Int[]

    t0 = time()

    # ------------------------------------------------------
    # Early stopping state
    # ------------------------------------------------------
    best_metric = Inf
    best_epoch = 0
    best_time = 0.0
    best_p = copy(p)
    best_full_eval = nothing
    no_improve_count = 0
    early_stopped = false
    stopped_epoch = n_epoch
    stopped_time = 0.0

    # ------------------------------------------------------
    # Training loop
    # ------------------------------------------------------
    for epoch in 1:n_epoch
        sample = rand(batch_size:ntotal)

        total_loss, data_loss, kreg, jreg, nfe, step_count, pred = loss_parts(p, sample)

        grad = ForwardDiff.gradient(pp -> begin
            l, _, _, _, _, _, _ = loss_parts(pp, sample)
            l
        end, p)

        grad_norm = norm(grad, 2)
        update!(opt, p, grad)

        push!(list_epoch, epoch)
        push!(list_total_loss, total_loss)
        push!(list_data_loss, data_loss)
        push!(list_kreg, kreg)
        push!(list_jreg, jreg)
        push!(list_grad, grad_norm)
        push!(list_nfe, nfe)
        push!(list_steps, step_count)
        push!(list_time, time() - t0)

        # Periodic full evaluation for fair convergence tracking
        full_eval = eval_full(p)
        push!(list_full_total, full_eval["total_loss"])
        push!(list_full_data, full_eval["data_loss"])
        push!(list_full_kreg, full_eval["kinetic_reg"])
        push!(list_full_jreg, full_eval["jac_reg"])
        push!(list_full_nfe, full_eval["nfe"])
        push!(list_full_steps, full_eval["step_count"])

        # Choose stopping metric
        current_metric = if stop_metric == :full_data_loss
            full_eval["data_loss"]
        elseif stop_metric == :full_total_loss
            full_eval["total_loss"]
        elseif stop_metric == :full_mae
            full_eval["mae_full"]
        else
            full_eval["data_loss"]
        end

        # Track best model
        if current_metric < best_metric - min_delta
            best_metric = current_metric
            best_epoch = epoch
            best_time = time() - t0
            best_p = copy(p)
            best_full_eval = full_eval
            no_improve_count = 0
        else
            no_improve_count += 1
        end

        if epoch % 100 == 0 || epoch == 1
            @printf("[%s] epoch=%d | total=%.4e | data=%.4e | full_data=%.4e | K=%.4e | J=%.4e | grad=%.3e | NFE=%d | steps=%d | patience=%d\n",
                run_name, epoch, total_loss, data_loss, full_eval["data_loss"], kreg, jreg, grad_norm, nfe, step_count, no_improve_count)
        end

        if epoch % n_plot == 0
            save_pred_plot(
                tsteps,
                full_eval["truth"],
                full_eval["pred"],
                joinpath(figdir, "pred_epoch_$(lpad(epoch, 6, '0')).png");
                title_text="$(run_name): prediction at epoch $epoch"
            )
            save_loss_grad_plot(
                list_total_loss,
                list_grad,
                joinpath(figdir, "loss_grad_epoch_$(lpad(epoch, 6, '0')).png")
            )
        end

        # Clean early stopping
        if epoch >= warmup_epochs && no_improve_count >= patience
            println("[$run_name] Early stopping at epoch $epoch")
            early_stopped = true
            stopped_epoch = epoch
            stopped_time = time() - t0
            break
        end
    end

    if !early_stopped
        stopped_epoch = n_epoch
        stopped_time = time() - t0
    end

    # Use best model for final comparison
    final_eval = isnothing(best_full_eval) ? eval_full(best_p) : best_full_eval

    results = Dict(
        "run_name" => run_name,
        "λK" => λK,
        "λJ" => λJ,
        "max_epoch_budget" => n_epoch,
        "patience" => patience,
        "min_delta" => min_delta,
        "warmup_epochs" => warmup_epochs,
        "stop_metric" => String(stop_metric),

        # training logs
        "epoch" => list_epoch,
        "total_loss" => list_total_loss,
        "data_loss" => list_data_loss,
        "kreg" => list_kreg,
        "jreg" => list_jreg,
        "grad_norm" => list_grad,
        "nfe" => list_nfe,
        "step_count" => list_steps,
        "wall_time" => list_time,

        # periodic full-eval logs
        "full_total_loss" => list_full_total,
        "full_data_loss" => list_full_data,
        "full_kreg" => list_full_kreg,
        "full_jreg" => list_full_jreg,
        "full_nfe" => list_full_nfe,
        "full_step_count" => list_full_steps,

        # convergence / stopping info
        "early_stopped" => early_stopped,
        "stopped_epoch" => stopped_epoch,
        "stopped_time" => stopped_time,
        "best_epoch" => best_epoch,
        "best_time" => best_time,
        "best_metric" => best_metric,

        # data + final best evaluation
        "tsteps" => tsteps,
        "normdata" => normdata,
        "final_eval" => final_eval
    )

    @save joinpath(outdir, "results.bson") results
    return results
end

# ==========================================================
# Comparison plots
# ==========================================================
function plot_comparison(resA, resB; nameA="Original", nameB="JOnly")
    dir = @__DIR__
    outdir = joinpath(dir, "figs", "comparison_jonly")
    ensure_dir(outdir)

    # 1. Loss vs epoch
    fig = figure(figsize=(7,5))
    plot(resA["epoch"], resA["total_loss"], label=nameA)
    plot(resB["epoch"], resB["total_loss"], label=nameB)
    yscale("log")
    xlabel("Epoch")
    ylabel("Training total loss")
    title("Training Loss vs Epoch")
    grid(true, alpha=0.3)
    legend()
    tight_layout()
    savefig(joinpath(outdir, "loss_vs_epoch.png"), dpi=150)
    close(fig)

    # 2. Full data loss vs epoch (best for convergence reading)
    fig = figure(figsize=(7,5))
    plot(resA["epoch"], resA["full_data_loss"], label=nameA)
    plot(resB["epoch"], resB["full_data_loss"], label=nameB)
    yscale("log")
    xlabel("Epoch")
    ylabel("Full-trajectory data loss")
    title("Full Data Loss vs Epoch")
    grid(true, alpha=0.3)
    legend()
    tight_layout()
    savefig(joinpath(outdir, "full_data_loss_vs_epoch.png"), dpi=150)
    close(fig)

    # 3. Loss vs wall-clock time
    fig = figure(figsize=(7,5))
    plot(resA["wall_time"], resA["full_data_loss"], label=nameA)
    plot(resB["wall_time"], resB["full_data_loss"], label=nameB)
    yscale("log")
    xlabel("Wall-clock time (s)")
    ylabel("Full-trajectory data loss")
    title("Full Data Loss vs Wall-clock Time")
    grid(true, alpha=0.3)
    legend()
    tight_layout()
    savefig(joinpath(outdir, "loss_vs_time.png"), dpi=150)
    close(fig)

    # 4. Gradient norm vs epoch
    fig = figure(figsize=(7,5))
    plot(resA["epoch"], resA["grad_norm"], label=nameA)
    plot(resB["epoch"], resB["grad_norm"], label=nameB)
    yscale("log")
    xlabel("Epoch")
    ylabel("Gradient norm")
    title("Gradient Norm vs Epoch")
    grid(true, alpha=0.3)
    legend()
    tight_layout()
    savefig(joinpath(outdir, "grad_vs_epoch.png"), dpi=150)
    close(fig)

    # 5. NFE vs epoch
    fig = figure(figsize=(7,5))
    plot(resA["epoch"], resA["full_nfe"], label=nameA)
    plot(resB["epoch"], resB["full_nfe"], label=nameB)
    xlabel("Epoch")
    ylabel("Full-trajectory NFE")
    title("Solver NFE vs Epoch")
    grid(true, alpha=0.3)
    legend()
    tight_layout()
    savefig(joinpath(outdir, "nfe_vs_epoch.png"), dpi=150)
    close(fig)

    # 6. Step count vs epoch
    fig = figure(figsize=(7,5))
    plot(resA["epoch"], resA["full_step_count"], label=nameA)
    plot(resB["epoch"], resB["full_step_count"], label=nameB)
    xlabel("Epoch")
    ylabel("Full-trajectory solver step count")
    title("Solver Step Count vs Epoch")
    grid(true, alpha=0.3)
    legend()
    tight_layout()
    savefig(joinpath(outdir, "steps_vs_epoch.png"), dpi=150)
    close(fig)

    # 7. Jacobian regularity vs epoch
    fig = figure(figsize=(7,5))
    plot(resA["epoch"], resA["full_jreg"], label=nameA)
    plot(resB["epoch"], resB["full_jreg"], label=nameB)
    yscale("log")
    xlabel("Epoch")
    ylabel("Mean Jacobian Frobenius penalty")
    title("Jacobian Smoothness vs Epoch")
    grid(true, alpha=0.3)
    legend()
    tight_layout()
    savefig(joinpath(outdir, "jacobian_vs_epoch.png"), dpi=150)
    close(fig)

    # 8. Kinetic regularity vs epoch
    fig = figure(figsize=(7,5))
    plot(resA["epoch"], resA["full_kreg"], label=nameA)
    plot(resB["epoch"], resB["full_kreg"], label=nameB)
    yscale("log")
    xlabel("Epoch")
    ylabel("Mean kinetic penalty")
    title("Kinetic Smoothness vs Epoch")
    grid(true, alpha=0.3)
    legend()
    tight_layout()
    savefig(joinpath(outdir, "kinetic_vs_epoch.png"), dpi=150)
    close(fig)

    # 9. True vs predicted trajectories
    t = resA["tsteps"]
    truth = resA["final_eval"]["truth"]
    predA = resA["final_eval"]["pred"]
    predB = resB["final_eval"]["pred"]

    fig, axs = subplots(3, 1, figsize=(8, 10))
    for i in 1:3
        ax = axs[i]
        ax.plot(t, truth[i, :], label="Truth", linewidth=2.0)
        ax.plot(t, predA[i, :], label=nameA, linewidth=2.0)
        ax.plot(t, predB[i, :], label=nameB, linewidth=2.0)
        ax.set_xscale("log")
        ax.set_xlabel("Time")
        ax.set_ylabel("y$i")
        ax.grid(true, alpha=0.3)
        if i == 1
            ax.legend()
        end
    end
    fig.tight_layout()
    fig.savefig(joinpath(outdir, "trajectory_compare.png"), dpi=150)
    close(fig)

    # 10. Error vs time
    errA = abs.(predA .- truth)
    errB = abs.(predB .- truth)

    fig, axs = subplots(3, 1, figsize=(8, 10))
    for i in 1:3
        ax = axs[i]
        ax.plot(t, errA[i, :], label="$nameA abs err", linewidth=2.0)
        ax.plot(t, errB[i, :], label="$nameB abs err", linewidth=2.0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Time")
        ax.set_ylabel("Abs error y$i")
        ax.grid(true, alpha=0.3)
        if i == 1
            ax.legend()
        end
    end
    fig.tight_layout()
    fig.savefig(joinpath(outdir, "error_vs_time.png"), dpi=150)
    close(fig)

    println("\n================ SUMMARY ================")
    println(rpad("Metric", 30), rpad(nameA, 18), nameB)

    @printf("%-30s %-18d %-18d\n",   "Max epoch budget",   resA["max_epoch_budget"], resB["max_epoch_budget"])
    @printf("%-30s %-18s %-18s\n",   "Early stopped",      string(resA["early_stopped"]), string(resB["early_stopped"]))
    @printf("%-30s %-18d %-18d\n",   "Stopped epoch",      resA["stopped_epoch"], resB["stopped_epoch"])
    @printf("%-30s %-18.3f %-18.3f\n","Stopped time (s)",  resA["stopped_time"], resB["stopped_time"])
    @printf("%-30s %-18d %-18d\n",   "Best epoch",         resA["best_epoch"], resB["best_epoch"])
    @printf("%-30s %-18.3f %-18.3f\n","Best time (s)",     resA["best_time"], resB["best_time"])

    @printf("%-30s %-18.6e %-18.6e\n","Final total loss",  resA["final_eval"]["total_loss"], resB["final_eval"]["total_loss"])
    @printf("%-30s %-18.6e %-18.6e\n","Final data loss",   resA["final_eval"]["data_loss"],  resB["final_eval"]["data_loss"])
    @printf("%-30s %-18.6e %-18.6e\n","Final MAE",         resA["final_eval"]["mae_full"],   resB["final_eval"]["mae_full"])
    @printf("%-30s %-18.6e %-18.6e\n","Final MSE",         resA["final_eval"]["mse_full"],   resB["final_eval"]["mse_full"])

    @printf("%-30s %-18.6e %-18.6e\n","Final kinetic reg", resA["final_eval"]["kinetic_reg"], resB["final_eval"]["kinetic_reg"])
    @printf("%-30s %-18.6e %-18.6e\n","Final Jacobian reg",resA["final_eval"]["jac_reg"],     resB["final_eval"]["jac_reg"])

    @printf("%-30s %-18d %-18d\n",   "Final NFE",         resA["final_eval"]["nfe"],         resB["final_eval"]["nfe"])
    @printf("%-30s %-18d %-18d\n",   "Final step count",  resA["final_eval"]["step_count"],  resB["final_eval"]["step_count"])

    println("==============================================\n")
end

# ==========================================================
# Summary
# ==========================================================
function save_summary(resA, resB, filepath; nameA="Original", nameB="JOnly")
    open(filepath, "w") do io
        println(io, "================ SUMMARY ================")
        println(io, rpad("Metric", 30), rpad(nameA, 18), nameB)

        @printf(io, "%-30s %-18d %-18d\n", "Max epoch budget", resA["max_epoch_budget"], resB["max_epoch_budget"])
        @printf(io, "%-30s %-18s %-18s\n", "Early stopped", string(resA["early_stopped"]), string(resB["early_stopped"]))
        @printf(io, "%-30s %-18d %-18d\n", "Stopped epoch", resA["stopped_epoch"], resB["stopped_epoch"])
        @printf(io, "%-30s %-18.3f %-18.3f\n", "Stopped time (s)", resA["stopped_time"], resB["stopped_time"])
        @printf(io, "%-30s %-18d %-18d\n", "Best epoch", resA["best_epoch"], resB["best_epoch"])
        @printf(io, "%-30s %-18.3f %-18.3f\n", "Best time (s)", resA["best_time"], resB["best_time"])

        @printf(io, "%-30s %-18.6e %-18.6e\n", "Final total loss", resA["final_eval"]["total_loss"], resB["final_eval"]["total_loss"])
        @printf(io, "%-30s %-18.6e %-18.6e\n", "Final data loss", resA["final_eval"]["data_loss"], resB["final_eval"]["data_loss"])
        @printf(io, "%-30s %-18.6e %-18.6e\n", "Final MAE", resA["final_eval"]["mae_full"], resB["final_eval"]["mae_full"])
        @printf(io, "%-30s %-18.6e %-18.6e\n", "Final MSE", resA["final_eval"]["mse_full"], resB["final_eval"]["mse_full"])

        @printf(io, "%-30s %-18.6e %-18.6e\n", "Final kinetic reg", resA["final_eval"]["kinetic_reg"], resB["final_eval"]["kinetic_reg"])
        @printf(io, "%-30s %-18.6e %-18.6e\n", "Final Jacobian reg", resA["final_eval"]["jac_reg"], resB["final_eval"]["jac_reg"])

        @printf(io, "%-30s %-18d %-18d\n", "Final NFE", resA["final_eval"]["nfe"], resB["final_eval"]["nfe"])
        @printf(io, "%-30s %-18d %-18d\n", "Final step count", resA["final_eval"]["step_count"], resB["final_eval"]["step_count"])

        println(io, "=========================================")
    end
end

# ==========================================================
# Main
# ==========================================================
function main()
    dir = @__DIR__
    ensure_dir(joinpath(dir, "results"))
    ensure_dir(joinpath(dir, "figs"))

    println("Running baseline...")
    baseline = make_experiment(
        λK=0.0,
        λJ=0.0,
        run_name="baseline_jonly",
        n_epoch=50000,
        ntotal=50,
        batch_size=50,
        n_plot=200,
        lr=0.005,
        patience=500,
        min_delta=1e-8,
        warmup_epochs=500,
        stop_metric=:full_data_loss
    )

    println("Running regularized...")
    regularized = make_experiment(
        λK=0,
        λJ=1e-5,
        run_name="regularized_jonly",
        n_epoch=50000,
        ntotal=50,
        batch_size=50,
        n_plot=200,
        lr=0.005,
        patience=500,
        min_delta=1e-8,
        warmup_epochs=500,
        stop_metric=:full_data_loss
    )

    plot_comparison(baseline, regularized; nameA="Original", nameB="JOnly")
    save_summary(baseline, regularized, joinpath(@__DIR__, "results", "summary_jonly.txt"))
    println("Done. See figs/comparison_jonly/")
end

main()