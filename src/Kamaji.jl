module Kamaji

using LinearAlgebra, Random, Dates
import YAML, HDF5, ForwardDiff

include("core/types.jl")
include("core/jet.jl")
include("core/registry.jl")
include("core/integrate.jl")
include("core/simulate.jl")
include("core/polytope.jl")
include("core/metrics.jl")

include("dynamics/double_integrator.jl")
include("dynamics/augmented_unicycle.jl")
include("dynamics/quadrotor.jl")
include("dynamics/fixed_wing.jl")
include("dynamics/constant_velocity.jl")
include("core/intruder.jl")
include("barriers/distance.jl")
include("barriers/separation.jl")
include("barriers/no_fly_zone.jl")
include("barriers/wall.jl")
include("mechanisms/even_surplus.jl")
include("mechanisms/capacity_split.jl")
include("nominal/goal_pd.jl")
include("nominal/unicycle_goto.jl")
include("nominal/quad_goto.jl")
include("nominal/wing_goto.jl")
include("filters/no_filter.jl")
include("filters/two_stage.jl")
include("scenarios/antipodal.jl")
include("scenarios/waypoint.jl")
include("scenarios/antipodal_fleet.jl")
include("scenarios/head_on.jl")

include("io/config.jl")
include("io/hdf5.jl")
include("campaign.jl")

export AbstractDynamics, AbstractBarrier, AbstractNominal,
       AbstractSafetyFilter, AbstractMechanism, AbstractScenario
export Agent, Intruder, Polytope, SimSettings
export register!, construct, stream, agent
export simulate, run_campaign, load_campaign, run_metrics

end
