# Output layout: docs/data-format.md. Arrays are written column-major, so a
# Julia (nx, N, T) array reads in Python (h5py) as (T, N, nx).

function git_info(dir = pkgdir(@__MODULE__))
    try
        root = normpath(readchomp(pipeline(`git -C $dir rev-parse --show-toplevel`; stderr=devnull)))
        commit = readchomp(pipeline(`git -C $dir rev-parse HEAD`; stderr=devnull))
        dirty = !isempty(readchomp(pipeline(`git -C $dir status --porcelain`; stderr=devnull)))
        commit, dirty, root
    catch
        "none", true, ""
    end
end

function write_meta(file, c::Campaign)
    m = HDF5.create_group(file, "meta")
    commit, dirty, eng_root = git_info()
    cfg_commit, cfg_dirty, cfg_root = git_info(dirname(c.path))
    a = HDF5.attributes(m)
    a["kamaji_version"] = string(pkgversion(@__MODULE__))
    a["git_commit"] = commit
    a["git_dirty"] = Int(dirty)
    if !isempty(cfg_root) && lowercase(cfg_root) != lowercase(eng_root)
        a["config_git_commit"] = cfg_commit
        a["config_git_dirty"] = Int(cfg_dirty)
    end
    a["julia_version"] = string(VERSION)
    a["created"] = string(now())
    a["campaign"] = c.path
    paths = sort(collect(keys(c.texts)))
    m["source_paths"] = paths
    m["source_texts"] = [c.texts[p] for p in paths]
end

# An empty array (a lone agent has no barrier terms) cannot be chunked.
compressed!(g, name, A) = isempty(A) ? HDF5.write_dataset(g, name, A) : HDF5.write_dataset(g, name, A; chunk=size(A), deflate=4)

function write_run(file, id, job, tr::Trace, agents, obstacles=AbstractBarrier[], intruders=[])
    g = HDF5.create_group(file, "runs/" * lpad(id, 6, '0'))
    a = HDF5.attributes(g)
    a["case"] = job.case
    a["seed"] = Int(job.seed)
    for (p, v) in job.overrides
        a["sweep:" * p] = v isa Union{Real,AbstractString,Vector{<:Real}} ? v : string(v)   # e.g. an obstacle list
    end
    classes = [ag.class for ag in agents]
    g["time"] = tr.t
    g["agent_class"] = classes
    for (key, src) in (("state", tr.x), ("control", tr.u), ("nominal", tr.unom))
        for cls in unique(classes)
            idx = findall(==(cls), classes)
            A = Float32.(stack(src[idx]; dims=2))   # (n, N_c, T)
            compressed!(g, "$key/$cls", A)
        end
    end
    for cls in unique(classes)
        idx = findall(==(cls), classes)
        dyn = agents[idx[1]].dyn
        P = stack([stack(position(dyn, xk) for xk in eachcol(tr.x[i])) for i in idx]; dims=2)
        compressed!(g, "position/$cls", Float32.(P))   # (npos, N_c, T)
        g["goal/$cls"] = stack(agents[i].goal for i in idx)   # (npos, N_c)
        if attitude(dyn, tr.x[idx[1]][:, 1]) !== nothing
            Rs = stack([stack(vec(attitude(dyn, xk)) for xk in eachcol(tr.x[i])) for i in idx]; dims=2)
            compressed!(g, "attitude/$cls", Float32.(Rs))   # (9, N_c, T), column-major R
        end
        a = HDF5.attributes(g["state/$cls"])
        a["names"] = state_names(dyn)
        a["dynamics"] = string(nameof(typeof(dyn)))
        a["category"] = agents[idx[1]].category
        for p in fieldnames(typeof(dyn))
            v = getfield(dyn, p)
            v isa Union{Real,Vector{<:Real}} && (a["param:$p"] = v)
        end
        HDF5.attributes(g["control/$cls"])["names"] = input_names(dyn)
    end
    for (k, b) in enumerate(obstacles)   # obstacles/<k>: attrs type and its parameters
        o = HDF5.create_group(g, "obstacles/$k")
        HDF5.attributes(o)["type"] = string(nameof(typeof(b)))
        for p in fieldnames(typeof(b))
            HDF5.attributes(o)[string(p)] = getfield(b, p)
        end
    end
    for (k, b) in enumerate(intruders)   # intruders/<k>: state (nx, T), position (npos, T)
        compressed!(g, "intruders/$k/state", Float32.(tr.xI[k]))
        compressed!(g, "intruders/$k/position", Float32.(stack(position(b.dyn, xk) for xk in eachcol(tr.xI[k]))))
        a = HDF5.attributes(g["intruders/$k"])
        a["dynamics"] = string(nameof(typeof(b.dyn)))
        a["category"] = b.category
        a["names"] = state_names(b.dyn)
        for p in fieldnames(typeof(b.dyn))
            v = getfield(b.dyn, p)
            v isa Union{Real,Vector{<:Real}} && (a["param:$p"] = v)
        end
    end
    for (name, D) in tr.diag
        compressed!(g, "diag/$name", Float32.(D))
    end
end

function write_summary(file, rows, axes)
    s = HDF5.create_group(file, "summary")
    for k in (:run_id, :case, :seed, :status, :wall_time, :min_separation)
        s[string(k)] = [r[k] for r in rows]
    end
    names = union((keys(r.metrics) for r in rows)...)
    for k in sort(collect(names))
        s["metric:" * k] = [get(r.metrics, k, NaN) for r in rows]
    end
    for ax in axes
        vals = [r.overrides[ax] for r in rows]
        s[ax] = all(v -> v isa Real, vals) ? Float64.(vals) : string.(vals)
    end
end
