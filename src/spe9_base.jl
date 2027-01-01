using Printf, Dates, LinearAlgebra, Serialization, Statistics, SHA
const PROC_LOAD = time_ns()
using JutulDarcy
const JD = JutulDarcy
const J = JD.Jutul
const ROOT = joinpath(dirname(@__DIR__),"work","spe9")
const RUNS = joinpath(ROOT, "runs")
const DAYS = 900
const TOL = (method=:newton, precond=:cpr, linear_solver=:bicgstab, tol_cnv=1e-3,
             tol_mb=1e-7, output_substates=true, info_level=-1)
BLAS.set_num_threads(1)
include("build_models.jl")

function force_signature(fac)
    inj = fac.control[:INJE1]
    return (inj.target.value, inj.injection_mixture, fac.limits[:INJE1])
end

function case_for_plan(original, plan)
    parsed = original.forces
    f0 = parsed[1][:Facility]
    @assert isapprox(f0.control[:INJE1].target.value * B, 5000; atol=1e-8)
    @assert isapprox(f0.limits[:INJE1].bhp/PSI, 4000; atol=1e-8)
    @assert all(f -> isapprox(f[:Facility].control[:INJE1].target.value * B,5000; atol=1e-8) &&
                    f[:Facility].limits[:INJE1] == f0.limits[:INJE1], parsed)
    forces = Vector{eltype(parsed)}(undef,DAYS)
    for d in 1:DAYS
        if d > 1 && view(plan,d,:) == view(plan,d-1,:)
            forces[d] = forces[d-1]
            continue
        end
        base = deepcopy(first(parsed))
        fac = base[:Facility]
        for (i,w) in enumerate(WELLS[2:end])
            @assert fac.control[w].target isa SurfaceOilRateTarget
            @assert isapprox(fac.limits[w].bhp/PSI, 1000; atol=1e-8)
            q = -plan[d,i+1]/B
            fac.control[w] = JD.replace_target(fac.control[w], SurfaceOilRateTarget(q))
            fac.limits[w] = merge(fac.limits[w], (orat=q,))
        end
        forces[d] = base
    end
    return J.JutulCase(original.model, fill(SEC,DAYS), forces; state0=original.state0,
                       parameters=original.parameters, start_date=original.start_date)
end

function component_inventory(state)
    rv = inventory(state[:Reservoir])
    wv = zeros(3)
    for w in WELLS
        wv .+= vec(sum(state[w][:TotalMasses], dims=2))
    end
    return rv, wv
end

function export_case(outdir, result, model, plan)
    states, dt, days = J.expand_to_ministeps(result.result)
    @assert last(days) == DAYS && isapprox(sum(dt), SEC*DAYS; atol=1e-4, rtol=0)
    @assert all(d -> isapprox(sum(dt[days .== d]), SEC; atol=1e-5, rtol=0), 1:DAYS)
    wells = result.wells.wells
    @assert Set(keys(wells)) == Set(WELLS)
    @assert length(dt) == length(result.wells.time)
    ends = [findlast(==(day), days) for day in 1:DAYS]
    t = cumsum(dt)./SEC
    export_mass(outdir, model, states, dt, ends)
    open(joinpath(outdir,"daily.csv"),"w") do daily
        emit(daily,"day,well,target_stb_d,bhp_limit_psia,bhp_psia,oil_stb_d,water_stb_d,gas_mscf_d,active_control,oil_stb,water_stb,gas_mscf,orat_fraction,rate_fraction,bhp_fraction,disabled_fraction,internal_mode_switches")
        open(joinpath(outdir,"accepted_steps.csv"),"w") do raw
            emit(raw,"day,well,time_day,dt_day,target_stb_d,bhp_psia,oil_stb_d,water_stb_d,gas_mscf_d,active_control")
            for (i,w) in enumerate(WELLS)
                v = wells[w]
                bhp = v[:bhp]./PSI
                oil = v[:orat].*B
                water = v[:wrat].*B
                gas = v[:grat].*(SEC / (0.028316846592*1000))
                modes = v[:control]
                @assert positive(bhp) && all(isfinite,oil) && all(isfinite,water) && all(isfinite,gas)
                @assert all(c -> c in (:orat,:rate,:bhp,:disabled), modes) "Unexpected modes $(unique(modes))"
                for j in eachindex(dt)
                    emit(raw,days[j],w,t[j],dt[j]/SEC,plan[days[j],i],bhp[j],oil[j],water[j],gas[j],modes[j])
                end
                left=1
                for (d,j) in enumerate(ends)
                    rg=left:j
                    wdt=dt[rg]./SEC
                    m=modes[rg]
                    fractions = [sum(wdt[m .== code]) for code in (:orat,:rate,:bhp,:disabled)]
                    switches = count(k->modes[k]!=modes[k-1], max(2,left):j)
                    emit(daily,d,w,plan[d,i],i==1 ? 4000 : 1000,bhp[j],oil[j],water[j],gas[j],modes[j],
                         sum(oil[rg].*wdt),sum(water[rg].*wdt),sum(gas[rg].*wdt),fractions...,switches)
                    left=j+1
                end
            end
        end
    end
end

function export_mass(outdir, model, states, dt, ends)
    rv0, wv0 = component_inventory(model.state0)
    initial = rv0 .+ wv0
    inflow, outflow = zeros(3), zeros(3)
    d = 1
    open(joinpath(outdir,"material_balance.csv"),"w") do io
        emit(io,"day,component,initial_reservoir_kg,initial_wells_kg,reservoir_kg,wells_kg,injected_kg,produced_kg,closure_kg,relative_to_initial")
        for j in eachindex(dt)
            rates = states[j][:Facility][:SurfaceComponentRates]
            inflow .+= vec(sum(max.(0.0,rates),dims=2)) .* dt[j]
            outflow .-= vec(sum(min.(0.0,rates),dims=2)) .* dt[j]
            j == ends[d] || continue
            rv,wv = component_inventory(states[j])
            closure = rv .+ wv .- initial .- inflow .+ outflow
            for (k, phase) in enumerate(("water", "oil", "gas"))
                emit(io,d,phase,rv0[k],wv0[k],rv[k],wv[k],inflow[k],outflow[k],closure[k],closure[k]/initial[k])
            end
            d+=1
        end
    end
end
