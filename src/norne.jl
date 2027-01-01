using JutulDarcy, Dates, LinearAlgebra, Serialization, TOML
const JD=JutulDarcy
const J=JD.Jutul
const DAY=86400.
const BAR=1e5
const TARGETS=Symbol.(["B-2H","B-3H","D-2H","E-2H"])
const START=DateTime(2004,7,1)
const FORECAST_DAYS=180
BLAS.set_num_threads(1)

csv(io,a...)=println(io,join(a,','))

function plan_for(path,name)
    plans=Dict{Tuple{Int,Symbol},NTuple{4,Float64}}()
    for line in Iterators.drop(eachline(path),1)
        c,stage,first_day,last_day,well,q,fraction,bhp,g,l=split(line,',')
        c==name || continue
        count=parse(Int,stage)
        @assert parse(Int,first_day)==60*(count-1)+1 && parse(Int,last_day)==60*count
        key=(count,Symbol(well))
        @assert !haskey(plans,key)
        plans[key] = (parse(Float64,q),parse(Float64,bhp),parse(Float64,g),parse(Float64,l))
    end
    @assert Set(keys(plans))==Set((s,w) for s in 1:3 for w in TARGETS)
    return plans
end

function prepare(base,plans,out)
    @assert DateTime(base.start_date)==START "Expected checkpoint with future native controls starting at 2004-07-01"
    interval_ends=cumsum(base.dt)./DAY
    @assert last(interval_ends)>=FORECAST_DAYS
    endpoints=sort!(unique!(vcat(collect(1.:FORECAST_DAYS),filter(x->0<x<FORECAST_DAYS,interval_ends))))
    dt=diff(vcat(0.,endpoints)).*DAY
    forces=Vector{eltype(base.forces)}(undef,length(dt))
    cache=Dict{Tuple{Int,Int},eltype(base.forces)}()
    audit=joinpath(out,"target_assembly.csv")
    native_record=open(audit,"w")
    csv(native_record,"forecast_day,native_period,stage,well,old_target_type,new_target_type,target_orat_sm3d,bhp_floor_bara,gas_limit_sm3d,liquid_limit_sm3d")
    for t in eachindex(dt)
        day=endpoints[t]
        native=searchsortedfirst(interval_ends,day)
        stage=min(Int(ceil(day/60)),3)
        f=get!(cache,(native,stage)) do
            src=base.forces[native]
            f=deepcopy(src)
            fac=f[:Facility]
            hist=src[:Facility]
            @assert keys(fac.control)==keys(hist.control)
            for w in TARGETS
                old=hist.control[w]
                @assert old isa ProducerControl "Target well not a producer at forecast start: $w period $native"
                @assert old.target isa JD.HistoricalReservoirVoidageTarget "Unexpected native base target, stop for review"
                q,pmin,gmax,lmax=plans[stage,w]
                current=fac.limits[w]
                qnative=-q/DAY
                pmin_pa=BAR*pmin
                # Explicit 1A operating caps, respecting any more stringent native limit.
                cap(lim,k,val)=hasproperty(lim,k) ? -min(abs(getproperty(lim,k)),abs(val)) : val
                native_pressure=hasproperty(current,:bhp) ? current.bhp : 0.
                pressure=max(native_pressure,pmin_pa)
                qg=cap(current,:grat,-gmax/DAY)
                ql=cap(current,:lrat,-lmax/DAY)
                fac.control[w]=JD.replace_target(old,SurfaceOilRateTarget(qnative))
                fac.limits[w]=merge(current,(orat=qnative,bhp=pressure,grat=qg,lrat=ql))
                csv(native_record,day,native,stage,w,nameof(typeof(old.target)),
                    nameof(typeof(fac.control[w].target)),q,pressure/BAR,-qg*DAY,-ql*DAY)
            end
            # Compare both the presence and contents of unchanged declarations.
            for w in keys(hist.control)
                w in TARGETS && continue
                @assert repr(fac.control[w])==repr(hist.control[w]) "Non-target control was modified"
                @assert repr(get(fac.limits,w,nothing))==repr(get(hist.limits,w,nothing)) "Non-target limits were modified"
            end
            return f
        end
        forces[t]=f
    end
    close(native_record)
    return J.JutulCase(base.model,dt,forces;state0=base.state0,parameters=base.parameters,
                       start_date=START,input_data=base.input_data)
end

function inventory(st,names)
    res=vec(sum(st[:Reservoir][:TotalMasses],dims=2))
    well=zeros(length(res))
    for w in names
        well .+= vec(sum(st[w][:TotalMasses],dims=2))
    end
    return res,well
end

function output(case,raw,out,initial,mins,elapsed,rss)
    rr=JD.ReservoirSimResult(case,raw)
    states,dt,index=J.expand_to_ministeps(raw)
    @assert !isempty(dt)
    t=cumsum(dt)
    ends=Dict(findlast(==(r),index)=>r for r in unique(index))
    names=sort!(collect(keys(rr.wells.wells)))
    @assert length(rr.wells.time)==length(dt)
    @assert all(isfinite,t) && all(>(0),dt)
    open(joinpath(out,"accepted_steps.csv"),"w") do a
        open(joinpath(out,"report_ends.csv"),"w") do e
            cols="report,day,dt_day,well,bhp_bara,oil_sm3d_production_positive,water_sm3d_production_positive,gas_sm3d_production_positive,actual_control,plan_orat_sm3_day,pressure_floor_bara"
            println(a,cols)
            println(e,cols)
            for w in names
                v=rr.wells.wells[w]
                for i in eachindex(dt)
                    f=case.forces[index[i]][:Facility]
                    bound=get(f.limits,w,nothing)
                    floor=hasproperty(bound,:bhp) ? bound.bhp/BAR : NaN
                    q=w in TARGETS ? -f.control[w].target.value*DAY : NaN
                    vals=(index[i],t[i]/DAY,dt[i]/DAY,w,v[:bhp][i]/BAR,-v[:orat][i]*DAY,
                        -v[:wrat][i]*DAY,-v[:grat][i]*DAY,v[:control][i],q,floor)
                    @assert all(isfinite,vals[5:8])
                    csv(a,vals...)
                    haskey(ends,i) && csv(e,vals...)
                end
            end
        end
    end
    flux_in=zeros(length(initial))
    flux_out=zeros(length(initial))
    maxrel=0.
    open(joinpath(out,"material_balance.csv"),"w") do b
        println(b,"report,day,component_index,initial_kg,final_kg,injected_kg,produced_kg,closure_kg,relative_closure")
        for i in eachindex(dt)
            r=states[i][:Facility][:SurfaceComponentRates]
            flux_in .+= vec(sum(max.(r,0.),dims=2)).*dt[i]
            flux_out .-= vec(sum(min.(r,0.),dims=2)).*dt[i]
            rw,ww=inventory(states[i],names)
            actual=rw+ww
            err=actual-initial-flux_in+flux_out
            maxrel=max(maxrel,maximum(abs.(err)./initial))
            for k in eachindex(initial)
                csv(b,index[i],t[i]/DAY,k,initial[k],actual[k],flux_in[k],flux_out[k],err[k],err[k]/initial[k])
            end
        end
    end
    stats=J.report_stats(raw.reports)
    complete=length(raw.states)==length(case.dt) && isapprox(t[end]/DAY,FORECAST_DAYS;rtol=0,atol=1e-8)
    open(joinpath(out,"summary.toml"),"w") do f
        TOML.print(f,Dict("completed"=>complete,"completed_days"=>t[end]/DAY,"accepted_steps"=>length(dt),
            "reports"=>length(raw.states),"newtons"=>stats.newtons,"linear_iterations"=>stats.linear_iterations,
            "solve_wall_seconds"=>elapsed,"setup_wall_seconds"=>mins,"peak_rss_bytes"=>rss,
            "max_relative_mass_closure"=>maxrel))
    end
    @assert complete
    @assert maxrel<1e-5
    return complete
end

function main(checkpoint,plans,name,out,grid)
    @assert isdir(out)
    base=deserialize(checkpoint)
    @assert base isa J.JutulCase
    case=prepare(base,plan_for(plans,name),out)
    println("ASSEMBLY_OK ",now(UTC)," ",length(case.dt)," reports")
    flush(stdout)
    grid=="coarse" && configure!(case)
    setup_s=@elapsed sim,cfg=JD.setup_reservoir_simulator(case;info_level=-1,output_substates=true,
                                  initial_dt=DAY,max_timestep=DAY)
    J.update_secondary_variables!(sim.storage,case.model,true)
    initial_r,initial_w=inventory(sim.storage.state0,sort!(collect(keys(JD.get_model_wells(case)))))
    initial=initial_r+initial_w
    @assert all(>(0),initial)
    println("SIMULATION_STARTED ",now(UTC));flush(stdout)
    elapsed=@elapsed raw=J.simulate!(sim,case.dt;forces=case.forces,config=cfg,restart=false,start_date=START)
    println("SIMULATION_RETURNED ",now(UTC));flush(stdout)
    output_s=@elapsed output(case,raw,out,initial,setup_s,elapsed,Sys.maxrss())
    extract_s=grid=="coarse" ? (@elapsed connections(case,raw,out,name)) : 0.
    write(joinpath(out,"extra.csv"),"export_s,extract_s\n$output_s,$extract_s\n")
    println("PASS ",name," ",now(UTC));flush(stdout)
end


const ROOT=joinpath(dirname(@__DIR__),"work")
const SOURCE=joinpath(ROOT,"norne")
const MODEL=joinpath(SOURCE,"coarse","coarse_checkpoint.jls")
const PLANS=joinpath(ROOT,"plans","Norne_schedules.csv")
const FINE=joinpath(SOURCE,"state","fine_checkpoint_ready.jls")
const MAP=joinpath(SOURCE,"coarse","completion_mapping.csv")
function configure!(case)
    reservoir=case.model.models[:Reservoir]
    sys=reservoir.system
    @assert JD.phase_indices(sys)==(1,2,3) || Tuple(JD.phase_indices(sys))==(1,2,3)
    @assert JD.has_disgas(sys)
    println("System ",typeof(sys)," VAPOIL ",JD.has_vapoil(sys)," surface densities ",JD.reference_densities(sys))
    append!(reservoir.output_variables,(:PhaseMobilities,:ShrinkageFactors,:PhaseMassDensities,:Saturations,:Rs))
    JD.has_vapoil(sys) && push!(reservoir.output_variables,:Rv)
    unique!(reservoir.output_variables)
    for w in TARGETS
        wm=case.model.models[w]
        @assert J.physical_representation(wm.domain) isa JD.SimpleWell
        append!(wm.output_variables,(:ShrinkageFactors,:PhaseMassDensities,:Saturations,:Rs))
        JD.has_vapoil(sys) && push!(wm.output_variables,:Rv)
        JD.well_has_explicit_pressure_drop(wm) && push!(wm.output_variables,:ConnectionPressureDrop)
        unique!(wm.output_variables)
        println(w," explicit_dp ",JD.well_has_explicit_pressure_drop(wm)," ",wm.output_variables)
        for f in case.forces
            @assert all(k->k==:mask || isnothing(f[w][k]),keys(f[w]))
            mask=get(f[w],:mask,nothing)
            if !isnothing(mask)
                @assert mask isa JD.PerforationMask
                @assert all(x->0<=x<=1,mask.values)
            end
        end
    end
    flush(stdout)
end
function connections(case,raw,out,name)
    states,dt,index=J.expand_to_ministeps(raw)
    sys=case.model.models[:Reservoir].system
    rho=JD.reference_densities(sys)
    fac=case.model.models[:Facility]
    map=Dict{Tuple{Symbol,Int},Tuple{Int,Float64}}()
    for line in Iterators.drop(eachline(MAP),1)
        well,i,cell,wi,cc,ret=split(line,',')
        @assert ret==wi
        map[(Symbol(well),parse(Int,i))]=(parse(Int,cc),parse(Float64,ret))
    end
    @assert length(map)==504
    @assert length(states)==length(dt)
    ends=cumsum(dt)./DAY
    println("Keys ",keys(states[1][:Reservoir])," ",keys(states[1][TARGETS[1]]))
    flush(stdout)
    open(joinpath(out,"connections.csv"),"w") do io
        println(io,"step,day,dt_s,well,completion,cell,WI_m3,mask,grid_P_Pa,BHP_Pa,H_Pa,dp_Pa,Sw,So,Sg,lambda_w,lambda_o,lambda_g,b_o,b_g,well_So,well_Sg,well_bo,well_bg,Rv,well_Rv,rhoOil,oil_kg_s,oil_sm3d,G_sm3d_bar,well_oil_kg,old_oil_kg,surface_oil_kg_s,phase_oil_sm3d,gas_oil_sm3d")
        for (i,st) in enumerate(states)
            before=i==1 ? case.state0 : states[i-1]
            r=st[:Reservoir]
            @assert !haskey(r,:PermeabilityMultiplier) && !haskey(r,:FullyMixedPolymerViscosityMultiplier)
            for w in TARGETS
                s=st[w]
                @assert !haskey(s,:MassFractions)
                well=case.model.models[w]
                cells=J.physical_representation(well.domain).perforations.reservoir
                wp=case.parameters[w]
                wi=wp[:WellIndices]
                gz=wp[:PerforationGravityDifference]
                mask=get(case.forces[index[i]][w],:mask,nothing)
                pos=JD.get_well_position(fac.domain,w)
                surface=st[:Facility][:SurfaceComponentRates][2,pos]
                for (j,c) in enumerate(cells)
                    @assert map[(w,j)]==(c,wi[j]) && wi[j]>0
                    phi=isnothing(mask) ? 1.0 : mask.values[j]
                    if haskey(s,:ConnectionPressureDrop)
                        H=gz[j]==0 ? 0.0 : s[:ConnectionPressureDrop][j]
                    else
                        H=gz[j]*0.5*(r[:PhaseMassDensities][2,c]+s[:PhaseMassDensities][2,1])
                    end
                    dp=r[:Pressure][c]-s[:Pressure][1]-H
                    conn=(dp=s[:Pressure][1]-r[:Pressure][c],WI=wi[j],gdz=gz[j],well=1,perforation=j,reservoir=c)
                    res=(Pressure=r[:Pressure],PhaseMobilities=r[:PhaseMobilities],PhaseMassDensities=r[:PhaseMassDensities],ShrinkageFactors=r[:ShrinkageFactors],Rs=r[:Rs])
                    sw=(Pressure=s[:Pressure],PhaseMassDensities=s[:PhaseMassDensities],ShrinkageFactors=s[:ShrinkageFactors],Saturations=s[:Saturations],Rs=s[:Rs])
                    haskey(s,:ConnectionPressureDrop) && (sw=merge(sw,(ConnectionPressureDrop=s[:ConnectionPressureDrop],)))
                    rv=JD.has_vapoil(sys) ? r[:Rv][c] : 0.
                    rvw=JD.has_vapoil(sys) ? s[:Rv][1] : 0.
                    if JD.has_vapoil(sys)
                        res=merge(res,(Rv=r[:Rv],))
                        sw=merge(sw,(Rv=s[:Rv],))
                    end
                    forces=JD.res_dp(conn,res,sw,sys)
                    @assert isapprox(forces[2],dp*wi[j];atol=1e-17,rtol=1e-11)
                    flux=zeros(3)
                    JD.multisegment_well_perforation_flux!(flux,sys,res,sw,rho,conn)
                    mo=r[:PhaseMobilities][:,c]
                    bo=r[:ShrinkageFactors][2,c]
                    bg=r[:ShrinkageFactors][3,c]
                    so=s[:Saturations][2,1]
                    sg=s[:Saturations][3,1]
                    bwo=s[:ShrinkageFactors][2,1]
                    bwg=s[:ShrinkageFactors][3,1]
                    go=dp<0 ? sum(mo)*so*bwo : mo[2]*bo
                    gg=forces[3]<0 ? sum(mo)*sg*bwg*rvw : mo[3]*bg*rv
                    g=phi*wi[j]*go*DAY*BAR
                    q=flux[2]*phi*DAY/rho[2]
                    qo=phi*forces[2]*go*DAY
                    qg=phi*forces[3]*gg*DAY
                    @assert isapprox(q,qo+qg;rtol=1e-10,atol=1e-8)
                    csv(io,i,ends[i],dt[i],w,j,c,wi[j],phi,r[:Pressure][c],s[:Pressure][1],H,dp,r[:Saturations][:,c]...,mo...,bo,bg,so,sg,bwo,bwg,rv,rvw,rho[2],flux[2]*phi,q,g,s[:TotalMasses][2,1],before[w][:TotalMasses][2,1],surface,qo,qg)
                end
            end
        end
    end
end
function batch()
    @assert VERSION==v"1.11.7" && Base.pkgversion(JD)==v"0.4.0"
    @assert Threads.nthreads()==BLAS.get_num_threads()==1
    name,grid,py=ARGS
    @assert grid in ("fine","coarse")
    startswith(name,"T") && grid=="fine" && @assert isfile(joinpath(ROOT,"release_gate.json"))
    out=joinpath(ROOT,"runs","Norne",name,grid)
    @assert !ispath(out)
    mkpath(out)
    seconds=@elapsed main(grid=="coarse" ? MODEL : FINE,PLANS,name,out,grid)
    write(joinpath(out,"wall.txt"),string(seconds))
    run(`$py -B -X utf8 $(joinpath(@__DIR__,"qc.py")) $name $grid`)
end
batch()
