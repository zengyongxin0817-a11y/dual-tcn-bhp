using JutulDarcy, LinearAlgebra, Dates, Serialization, SHA
const JD=JutulDarcy
const J=JD.Jutul
const G=JD.GeoEnergyIO
const DAY=86400.
const BAR=1.e5
BLAS.set_num_threads(1)

emit(io, args...) = println(io, join(args, ','))
function inventory(s,wells)
    res=vec(sum(s[:Reservoir][:TotalMasses],dims=2))
    well=zeros(3)
    for w in wells
        well .+= vec(sum(s[w][:TotalMasses],dims=2))
    end
    return res,well
end

function main(deck,out,limit)
    expected=DateTime(2004,7,1)
    data_dir=joinpath(out,"warm_history")
    @assert !ispath(data_dir)
    mkdir(data_dir)
    println("LOAD_DECK ",deck," ",now(UTC)); flush(stdout)
    parse_s=@elapsed d=G.parse_data_file(deck)
    setup_s=@elapsed c=JD.setup_case_from_data_file(d;verbose=true)
    # START is explicit in the unmodified deck. GeoEnergyIO 1.2.3 does not populate JutulCase.start_date.
    @assert occursin(r"(?im)^\s*START\s*\r?\n\s*06\s+'NOV'\s+1997\s*/",read(deck,String))
    start_date=DateTime(1997,11,6)
    ends=cumsum(c.dt)
    target=Dates.value(expected-start_date)/1000
    n=only(findall(t->isapprox(t,target;atol=1e-4,rtol=0),ends))
    @assert n==187 && target==2429DAY
    length_report=min(n,limit)
    println("SCHEDULE_CHECK target_report=",n," day=",target/DAY," future_count=",length(ends)-n," execute=",length_report)
    flush(stdout)
    wells=sort!(collect(keys(JD.get_model_wells(c))))
    pv=c.parameters[:Reservoir][:StaticFluidVolume]
    sim,cfg=JD.setup_reservoir_simulator(c;output_substates=true,info_level=0)
    J.update_secondary_variables!(sim.storage,c.model,true)
    ri,wi=inventory(sim.storage.state0,wells)
    initial=ri.+wi
    @assert all(x->isfinite(x)&&x>0,initial)
    t=Ref(0.)
    report_id=Ref(0)
    injected=zeros(3)
    produced=zeros(3)
    component_error=zeros(3)
    final=Ref{Any}(nothing)
    specs=[
        "accepted_steps.csv"=>"report,well,time_day,dt_day,bhp_bar,oil_m3_day,water_m3_day,gas_m3_day,active_control",
        "well_report_ends.csv"=>"report,well,time_day,bhp_bar,oil_m3_day,water_m3_day,gas_m3_day,active_control,oil_m3,water_m3,gas_m3",
        "pressure_report_ends.csv"=>"report,time_day,pvweighted_pressure_bar,min_bar,max_bar",
        "component_balance.csv"=>"report,time_day,component,initial_reservoir_kg,initial_wells_kg,reservoir_kg,wells_kg,injected_kg,produced_kg,closure_kg,relative_to_initial",
        "history_report_stats.csv"=>"report,time_day,accepted,rejected,report_peak_rss_bytes"
    ]
    logs=[open(joinpath(data_dir,name),"w") for (name,_) in specs]
    var=(:orat,:wrat,:grat)
    for (io,(_,header)) in zip(logs,specs)
        println(io,header)
    end
    function capture(state,report)
        idx=report_id[]+=1
        dx=J.report_timesteps([report];ministeps=true)
        steps=haskey(state,:substates) ? vcat(state[:substates],[state]) : [state]
        @assert length(dx)==length(steps) && !isempty(dx)
        @assert isapprox(sum(dx),c.dt[idx];atol=1e-4,rtol=0)
        wt=JD.full_well_outputs(c.model,steps,fill(c.forces[idx],length(steps));
            targets=(JD.BottomHolePressureTarget,JD.SurfaceOilRateTarget,JD.SurfaceWaterRateTarget,JD.SurfaceGasRateTarget))
        times=t[].+cumsum(dx)
        for name in wells
            v=wt[name]
            for j in eachindex(steps)
                emit(logs[1],idx,name,times[j]/DAY,dx[j]/DAY,v[:bhp][j]/BAR,
                    v[:orat][j]*DAY,v[:wrat][j]*DAY,v[:grat][j]*DAY,v[:control][j])
            end
            volumes=[dot(v[k],dx) for k in var]
            emit(logs[2],idx,name,last(times)/DAY,last(v[:bhp])/BAR,
                last(v[:orat])*DAY,last(v[:wrat])*DAY,last(v[:grat])*DAY,last(v[:control]),volumes...)
        end
        for j in eachindex(steps)
            rates=steps[j][:Facility][:SurfaceComponentRates]
            injected .+= vec(sum(max.(0.,rates),dims=2)).*dx[j]
            produced .-= vec(sum(min.(0.,rates),dims=2)).*dx[j]
        end
        r,w=inventory(state,wells)
        closure=(r.+w).-initial.-injected.+produced
        component_error .= max.(component_error,abs.(closure./initial))
        t[]=last(times)
        for (i,k) in enumerate(("water","oil","gas"))
            emit(logs[4],idx,t[]/DAY,k,ri[i],wi[i],r[i],w[i],injected[i],produced[i],closure[i],closure[i]/initial[i])
        end
        p=state[:Reservoir][:Pressure]./BAR
        @assert all(isfinite,p)
        emit(logs[3],idx,t[]/DAY,dot(p,pv)/sum(pv),minimum(p),maximum(p))
        emit(logs[5],idx,t[]/DAY,length(dx),length(report[:ministeps])-length(dx),Sys.maxrss())
        foreach(flush,logs)
        if idx==length_report
            final[]=copy(state)
            pop!(final[],:substates,nothing)
        end
        if idx%10==0 || idx==length_report
            println("COMPLETED_REPORT ",idx," day=",t[]/DAY," rss=",Sys.maxrss())
            flush(stdout)
        end
        return J.JUTUL_OUTPUT_TYPE()
    end
    cfg[:output_function]=capture
    try
        solve_s=@elapsed raw=J.simulate!(sim,c.dt[1:length_report];forces=c.forces[1:length_report],config=cfg,start_date=start_date)
        @assert report_id[]==length_report && isapprox(t[],ends[length_report];atol=1e-4,rtol=0)
        @assert final[]!==nothing && all(isfinite,component_error)
        stats=J.report_stats(raw.reports)
        open(joinpath(data_dir,"solver_stats.csv"),"w") do io
            emit(io,"reports,end_day,ministeps,newtons,linear_iterations,parse_s,setup_s,solve_s,process_max_rss,max_water_closure,max_oil_closure,max_gas_closure")
            emit(io,length_report,t[]/DAY,stats.ministeps,stats.newtons,stats.linear_iterations,parse_s,setup_s,solve_s,Sys.maxrss(),component_error...)
        end
    finally
        foreach(close,logs)
    end
    length_report==n || return
    @assert maximum(component_error)<1e-5
    native_state=final[]
    for (key,model) in pairs(c.model.models)
        primary_keys=keys(J.get_primary_variables(model))
        @assert all(k->haskey(native_state[key],k),primary_keys) (key,keys(native_state[key]),primary_keys)
    end
    restart=J.JutulCase(c.model,c.dt[n+1:end],c.forces[n+1:end];
        state0=native_state,parameters=c.parameters,start_date=expected,input_data=c.input_data)
    path=joinpath(out,"fine_checkpoint.jls")
    @assert !ispath(path)
    serialize(path*".pending",restart)
    mv(path*".pending",path)
    check=deserialize(path)
    @assert check.start_date==expected && check.dt==c.dt[n+1:end]
    @assert check.state0[:Reservoir][:Pressure]==native_state[:Reservoir][:Pressure]
    open(joinpath(out,"fine_checkpoint_receipt.txt"),"w") do io
        println(io,"deck_path=",abspath(deck))
        println(io,"deck_sha256=",bytes2hex(open(sha256,deck)))
        println(io,"checkpoint_date=",expected)
        println(io,"historical_report=",n)
        println(io,"checkpoint_day=",target/DAY)
        println(io,"future_start_report=",n+1)
        println(io,"future_native_report_count=",length(restart.dt))
        println(io,"future_native_first_interval_days=",first(restart.dt)/DAY)
        println(io,"max_abs_component_balance_fraction=",maximum(component_error))
        println(io,"checkpoint_sha256=",bytes2hex(open(sha256,path)))
    end
    println("CHECKPOINT_WRITTEN ", path)
end
main(ARGS[1],ARGS[2],parse(Int,ARGS[3]))
