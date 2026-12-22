function run_one(c::Campaign, job)
    t0 = time()
    try
        agents, x0, sf, settings, obs, intr = build_run(c, job.overrides, job.seed)
        tr = simulate(agents, x0, sf, settings; obstacles=obs, intruders=intr)
        (status="ok", trace=tr, agents=agents, obstacles=obs, intruders=intr, metrics=run_metrics(tr, agents; goal_tol=settings.goal_tol), wall_time=time() - t0)
    catch e
        (status=sprint(showerror, e), trace=nothing, agents=nothing, obstacles=nothing, intruders=nothing, metrics=Dict{String,Float64}(), wall_time=time() - t0)
    end
end

keep_trace(policy, status) = policy == "all" || (policy == "failures" && status != "ok")

yaml_str(s) = "\"" * escape_string(string(s)) * "\""

"Write `manifest.yaml`: what the execution was, when, from which code, and how it went."
function write_manifest(dir, c, note, started; finished=nothing, rows=nothing)
    commit, dirty, eng_root = git_info()
    cfg_commit, cfg_dirty, cfg_root = git_info(dirname(c.path))
    open(joinpath(dir, "manifest.yaml"), "w") do io
        println(io, "name: ", yaml_str(c.config["name"]))
        println(io, "group: ", yaml_str(c.config["group"]))
        println(io, "description: ", yaml_str(c.config["description"]))
        println(io, "note: ", yaml_str(note))
        println(io, "status: ", rows === nothing ? "running" : "complete")
        println(io, "started: ", yaml_str(Dates.format(started, "yyyy-mm-dd HH:MM:SS")))
        finished === nothing || println(io, "finished: ", yaml_str(Dates.format(finished, "yyyy-mm-dd HH:MM:SS")))
        rel_campaign = try
            replace(relpath(c.path, pkgdir(@__MODULE__)), "\\" => "/")
        catch
            replace(abspath(c.path), "\\" => "/")
        end
        println(io, "campaign_file: ", yaml_str(rel_campaign))
        println(io, "git_commit: ", yaml_str(commit))
        println(io, "git_dirty: ", dirty)
        if !isempty(cfg_root) && lowercase(cfg_root) != lowercase(eng_root)
            println(io, "config_git_commit: ", yaml_str(cfg_commit))
            println(io, "config_git_dirty: ", cfg_dirty)
        end
        println(io, "threads: ", Threads.nthreads())
        if rows !== nothing
            println(io, "runs: ", length(rows))
            println(io, "runs_ok: ", count(r -> r.status == "ok", rows))
            println(io, "wall_time_s: ", round((finished - started).value / 1000; digits=1))
        end
    end
end

"""
    run_campaign(path; note="", root=joinpath(pkgdir(Kamaji), "runs"), check=false)

Run every (case, seed) of the campaign file at `path` across all Julia threads. Each call
makes a new folder `root/<group>/<yyyy-mm-dd_HHMM>_<name>/` holding `campaign.h5`,
`manifest.yaml`, and copies of the config files; returns that folder. When `check=true`,
throws an error after saving the output files if any run failed (`status != "ok"`).
Start Julia with `-t auto` to use every core.
"""
function run_campaign(path::AbstractString; note::AbstractString="", root=joinpath(pkgdir(@__MODULE__), "runs"), check::Bool=false)
    c = load_campaign(path)
    cs, seeds = cases(c), run_seeds(c)
    jobs = [(case=i, seed=s, overrides=cs[i]) for i in eachindex(cs) for s in seeds]
    policy = get(c.config, "trace", "all")
    policy in ("all", "failures", "none") || error("trace must be all, failures or none; got \"$policy\"")
    started = now()
    base = joinpath(root, c.config["group"], Dates.format(started, "yyyy-mm-dd_HHMM") * "_" * c.config["name"])
    dir, n = base, 1
    while isdir(dir)
        dir = "$(base)_$(n += 1)"
    end
    mkpath(dir)
    for (p, text) in c.texts
        dest = joinpath(dir, "config", basename(dirname(p)), basename(p))
        mkpath(dirname(dest))
        write(dest, text)
    end
    write_manifest(dir, c, note, started)
    out = joinpath(dir, "campaign.h5")
    println("$(length(jobs)) runs ($(length(cs)) cases × $(length(seeds)) seeds) on $(Threads.nthreads()) threads → $dir")
    rows = HDF5.h5open(out, "w") do file
        write_meta(file, c)
        ch = Channel{Any}(64)
        # HDF5 is not thread-safe: only this task touches the file.
        writer = @async begin
            rows = []
            for (id, job, r) in ch
                r.trace !== nothing && keep_trace(policy, r.status) && write_run(file, id, job, r.trace, r.agents, r.obstacles, r.intruders)
                r.status == "ok" || println("\nrun $id failed: $(r.status)")
                push!(rows, (run_id=id, case=job.case, seed=Int(job.seed), status=r.status, wall_time=r.wall_time,
                             min_separation=r.trace === nothing ? NaN : r.trace.min_separation, metrics=r.metrics,
                             overrides=job.overrides))
                print("\r$(length(rows))/$(length(jobs)) done")
            end
            sort!(rows; by=r -> r.run_id)
        end
        Threads.@threads for id in eachindex(jobs)
            put!(ch, (id, jobs[id], run_one(c, jobs[id])))
        end
        close(ch)
        rows = fetch(writer)
        write_summary(file, rows, sort(collect(keys(cs[1]))))
        rows
    end
    write_manifest(dir, c, note, started; finished=now(), rows)
    println()
    n_fail = count(r -> r.status != "ok", rows)
    check && n_fail > 0 && error("$n_fail of $(length(rows)) run(s) failed in $(c.path) (output saved to $dir)")
    dir
end
