const CAMPAIGN_KEYS = Set(["name", "group", "description", "scenario", "filter", "sim", "seed", "seeds_per_case", "sweep", "cases", "trace"])
const SCENARIO_KEYS = Set(["generator", "vehicles", "nominal"])
const VEHICLE_KEYS = Set(["dynamics", "category"])

"""
A campaign file with its scenario and vehicle files inlined. `texts` keeps every
source file verbatim (path => contents) for provenance in the output file.
"""
struct Campaign
    path::String
    config::Dict{String,Any}
    texts::Dict{String,String}
end

function check_keys(d, allowed, file)
    extra = setdiff(keys(d), allowed)
    isempty(extra) || error("$file: unknown keys $(collect(extra)); allowed: $(sort(collect(allowed)))")
end

function load_campaign(path::AbstractString)
    path = abspath(path)
    texts = Dict{String,String}()
    read_yaml(p) = (texts[p] = read(p, String); YAML.load(texts[p]; dicttype=Dict{String,Any}))
    cfg = read_yaml(path)
    check_keys(cfg, CAMPAIGN_KEYS, path)
    spath = normpath(joinpath(dirname(path), cfg["scenario"]))
    scen = read_yaml(spath)
    check_keys(scen, SCENARIO_KEYS, spath)
    scen["vehicles"] = Dict{String,Any}(name => read_yaml(normpath(joinpath(dirname(spath), file)))
                                        for (name, file) in scen["vehicles"])
    for (name, v) in scen["vehicles"]
        check_keys(v, VEHICLE_KEYS, "vehicle file of class $name")
    end
    cfg["scenario"] = scen
    for k in ("name", "group", "description")
        haskey(cfg, k) || error("$path: missing required key \"$k\"")
    end
    Campaign(path, cfg, texts)
end

# Set a nested value by dotted path, e.g. "scenario.generator.n_agents".
function setpath!(d, path, v)
    ks = split(path, '.')
    for k in ks[1:end-1]
        haskey(d, k) || error("sweep path \"$path\": no key \"$k\"")
        d = d[k]
    end
    haskey(d, ks[end]) || error("sweep path \"$path\": no key \"$(ks[end])\"")
    d[ks[end]] = v
end

"""
Cases as override dicts: the Cartesian product of the `sweep` axes, or the explicit list
`cases` (each a map from dotted path to value, all with the same paths), e.g. samples of a
Latin hypercube.
"""
function cases(c::Campaign)
    if haskey(c.config, "cases")
        haskey(c.config, "sweep") && error("$(c.path): give `sweep` or `cases`, not both")
        return [Dict{String,Any}(d) for d in c.config["cases"]]
    end
    sweep = get(c.config, "sweep", nothing)
    isnothing(sweep) && return [Dict{String,Any}()]
    axes = sort(collect(keys(sweep)))
    [Dict{String,Any}(zip(axes, vals)) for vals in vec(collect(Iterators.product((sweep[a] for a in axes)...)))]
end

"Seeds shared across cases, so runs of different cases are paired by seed."
run_seeds(c::Campaign) = rand(stream(get(c.config, "seed", 1), :runs), UInt32, get(c.config, "seeds_per_case", 1))

"Build everything one run needs from the campaign config plus one case's overrides."
function build_run(c::Campaign, overrides, seed)
    cfg = deepcopy(c.config)
    for (p, v) in overrides
        setpath!(cfg, p, v)
    end
    scen = cfg["scenario"]
    # `nominal` is one controller for every class, or a map from class name to controller.
    nom = scen["nominal"]
    nominal(name) = construct(haskey(nom, "type") ? nom : nom[name])
    vehicles = Dict(name => (dyn=construct(v["dynamics"]), nominal=nominal(name), category=get(v, "category", ""))
                    for (name, v) in scen["vehicles"])
    gen = construct(scen["generator"])
    agents, x0 = generate(gen, vehicles, seed)
    settings = SimSettings(; (Symbol(k) => v for (k, v) in cfg["sim"])...)
    agents, x0, construct(cfg["filter"]), settings, obstacles(gen), intruders(gen)
end
