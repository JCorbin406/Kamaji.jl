# YAML `type:` names → constructors. Every configurable type is a `Base.@kwdef`
# struct, so unknown keys raise "unsupported keyword argument". Nested dicts with
# a `type` key (a filter's barrier or mechanism), and lists of them, are built the same way.
const REGISTRY = Dict{String,Type}()

register!(T::Type) = (REGISTRY[string(nameof(T))] = T)

function construct(d::AbstractDict)
    name = d["type"]
    haskey(REGISTRY, name) || error("unknown type \"$name\"; registered: $(sort(collect(keys(REGISTRY))))")
    typed(v) = v isa AbstractDict && haskey(v, "type")
    build(v) = typed(v) ? construct(v) : v isa AbstractVector && !isempty(v) && all(typed, v) ? construct.(v) : v
    REGISTRY[name](; (Symbol(k) => build(v) for (k, v) in d if k != "type")...)
end
