# Usage: julia --project -t auto bin/sim.jl run <campaign.yaml> [--note "why this run"] [--root <runs_dir>]
using Kamaji

function parse_cli(args)
    (length(args) >= 2 && args[1] == "run") || return nothing
    path = args[2]
    note = ""
    root = nothing
    i = 3
    while i <= length(args)
        if args[i] == "--note" && i + 1 <= length(args)
            note = args[i + 1]
            i += 2
        elseif args[i] == "--root" && i + 1 <= length(args)
            root = args[i + 1]
            i += 2
        else
            return nothing
        end
    end
    return (path=path, note=note, root=root)
end

parsed = parse_cli(ARGS)
if parsed !== nothing
    try
        if parsed.root === nothing
            run_campaign(parsed.path; note=parsed.note, check=true)
        else
            run_campaign(parsed.path; note=parsed.note, root=parsed.root, check=true)
        end
    catch e
        println(stderr, "ERROR: ", sprint(showerror, e))
        exit(1)
    end
else
    println("usage: julia --project -t auto bin/sim.jl run <campaign.yaml> [--note \"why this run\"] [--root <runs_dir>]")
    exit(1)
end
