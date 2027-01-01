include("spe9_base.jl")
const HERE=dirname(@__DIR__)
const ORIGINAL=ROOT
hashfile(p) = bytes2hex(open(sha256,p))
@assert VERSION==v"1.11.7" && Base.pkgversion(JD)==v"0.4.0"
@assert Base.pkgversion(J)==v"0.5.5" && Base.pkgversion(JD.GeoEnergyIO)==v"1.2.3"
@assert Threads.nthreads()==BLAS.get_num_threads()==1
@assert ROOT==ORIGINAL
const C2=joinpath(ORIGINAL,"models","coarse2.jls")
const OUT=joinpath(HERE,"work","runs","SPE9")
function configure!(case)
    r=case.model.models[:Reservoir]
    append!(r.output_variables,(:PhaseMobilities,:ShrinkageFactors,:PhaseMassDensities))
    unique!(r.output_variables)
    for w in WELLS
        wm=case.model.models[w]
        @assert JD.well_has_explicit_pressure_drop(wm)
        append!(wm.output_variables,(:ConnectionPressureDrop,:ShrinkageFactors,:Rs))
        unique!(wm.output_variables)
    end
end
function static_check(case)
    @assert length(res(case)[:StaticFluidVolume])==2340
    @assert length(res(case)[:Transmissibilities])==6489
    table=readlines(joinpath(ORIGINAL,"audit","completions.csv"))
    rows=[split(line,',') for line in table if startswith(line,"coarse2,")]
    @assert length(rows)==80
    sim,config=JD.setup_reservoir_simulator(case;TOL...,initial_dt=SEC,max_timestep=SEC)
    JD.CaseValidation.validate(case;info_level=-2)
    state=sim.storage.state0
    @assert state[:Reservoir][:Transmissibilities]==res(case)[:Transmissibilities]
    count=0
    for w in WELLS
        c=J.physical_representation(case.model.models[w].domain).perforations.reservoir
        wi=case.parameters[w][:WellIndices]
        @assert length(c)==length(wi)==(w==:INJE1 ? 5 : 3)
        for j in eachindex(c)
            count+=1
            t=rows[count]
            @assert t[2]==string(w) && parse(Int,t[3])==j
            @assert c[j]==parse(Int,t[8])
            @assert wi[j]==parse(Float64,t[10])==parse(Float64,t[11])==state[w][:WellIndices][j]
            @assert wi[j]>0
        end
    end
    @assert count==80
    println("Static C2 snapshot, simulator assembly and source WI all agree for ",count," connections")
    println("Julia ",VERSION," JD ",Base.pkgversion(JD)," Jutul ",Base.pkgversion(J)," GeoEnergyIO ",Base.pkgversion(JD.GeoEnergyIO))
    println("CPU ",Sys.cpu_info()[1].model," threads ",Threads.nthreads()," BLAS ",BLAS.get_num_threads())
    println("C2 ",hashfile(C2)," schedule ",hashfile(Xpath))
    println("Output request ",case.model.models[:Reservoir].output_variables)
    flush(stdout)
end
const Xpath=joinpath(HERE,"work","plans","SPE9_schedules.csv")
function proposals()
    @assert hashfile(Xpath)=="9f6bce9471a3b7029b8030720b7dffce76a9d81bbbb1be3417261e6e8acb21df"
    plans=Dict{String,Matrix{Int}}()
    for line in Iterators.drop(eachline(Xpath),1)
        id,well,stage,a,b,q,stratum=split(line,',')
        plan=get!(plans,id) do
            r=zeros(Int,DAYS,length(WELLS))
            r[:,1].=5000
            r
        end
        j=findfirst(==(Symbol(well)),WELLS)
        ds=parse(Int,a):parse(Int,b)
        @assert j>1 && all(iszero,plan[ds,j])
        plan[ds,j].=parse(Int,q)
    end
    @assert length(plans)==200 && all(p->all(x->100<=x<=1500,p[:,2:end]),values(plans))

    return plans
end
function save_connections(dir,case,result,id)
    states,dt,day=J.expand_to_ministeps(result.result)
    n=length(states)
    @assert n>=900 && all(dt.>0.) && isapprox(sum(dt),SEC*DAYS;atol=1e-6)
    sys=case.model.models[:Reservoir].system
    rho=JD.reference_densities(sys)
    @assert JD.has_disgas(sys) && !JD.has_vapoil(sys)
    @assert all(isapprox.(collect(rho),[1009.4995802903419,720.6001859556211,1.127539636893054]))
    fac=case.model.models[:Facility]
    println("Accepted states ",n," ",id," ",keys(states[1][:Reservoir])," ",keys(states[1][:PRODU2]))
    open(joinpath(dir,"connections.f64"),"w") do io
        for (t,st) in enumerate(states)
            fullprev=t==1 ? case.state0 : states[t-1]
            rs=st[:Reservoir]
            prev=fullprev[:Reservoir]
            @assert !haskey(rs,:PermeabilityMultiplier) && !haskey(rs,:FullyMixedPolymerViscosityMultiplier)
            r=(Pressure=rs[:Pressure],PhaseMobilities=rs[:PhaseMobilities],PhaseMassDensities=rs[:PhaseMassDensities],ShrinkageFactors=rs[:ShrinkageFactors],Rs=rs[:Rs])
            fs=st[:Facility]
            for (i,w) in enumerate(WELLS)
                i==1 && continue
                s=st[w]
                before=fullprev[w]
                mass=s[:TotalMasses][:,1]
                old=before[:TotalMasses][:,1]
                dm=(mass-old)/dt[t]
                pos=JD.get_well_position(fac.domain,w)
                surface=fs[:SurfaceComponentRates][:,pos]
                wp=case.parameters[w]
                wm=case.model.models[w]
                cells=J.physical_representation(wm.domain).perforations.reservoir
                wi=wp[:WellIndices]
                gz=wp[:PerforationGravityDifference]
                lag=zeros(length(wi))
                JD.update_producer_connection_pressure_drop!(lag,cells,gz,wi,prev[:PhaseMassDensities],prev[:PhaseMobilities],prev[:Pressure],before[:Pressure],nothing,1)
                @assert !haskey(s,:MassFractions)
                well=(Pressure=s[:Pressure],ConnectionPressureDrop=s[:ConnectionPressureDrop],TotalMasses=s[:TotalMasses],PhaseMassDensities=s[:PhaseMassDensities],ShrinkageFactors=s[:ShrinkageFactors],Saturations=s[:Saturations],Rs=s[:Rs])
                for (j,c) in enumerate(cells)
                    conn=(dp=s[:Pressure][1]-r.Pressure[c],WI=wi[j],gdz=gz[j],well=1,perforation=j,reservoir=c)
                    v=zeros(3)
                    JD.multisegment_well_perforation_flux!(v,sys,r,well,rho,conn)
                    row=Float64[t,day[t],dt[t],i,j,c,wi[j],gz[j],rs[:Pressure][c],s[:Pressure][1],s[:ConnectionPressureDrop][j],rs[:Rs][c],rs[:Saturations][:,c]...,rs[:PhaseMobilities][:,c]...,rs[:ShrinkageFactors][:,c]...,rs[:PhaseMassDensities][:,c]...,mass...,dm...,surface...,v...,s[:Saturations][:,1]...,s[:ShrinkageFactors][:,1]...,s[:PhaseMassDensities][:,1]...,s[:Rs][1],lag[j],old...]
                    @assert length(row)==50
                    write(io,row)
                end
            end
        end
    end
end
function simulate_case(id,grid,plan,dir)
    start=time_ns()
    setup=@elapsed begin
        original=deserialize(grid=="coarse" ? C2 : joinpath(ORIGINAL,"models","fine.jls"))
        @assert length(res(original)[:StaticFluidVolume])==(grid=="coarse" ? 2340 : 9000)
        case=case_for_plan(original,plan)
        grid=="coarse" && configure!(case)
        for i in 1:DAYS
            f=case.forces[i][:Facility]
            @assert force_signature(f)==force_signature(original.forces[1][:Facility])
            for (j,w) in enumerate(WELLS[2:end])
                @assert f.control[w].target.value==f.limits[w].orat==-plan[i,j+1]/B
                @assert f.limits[w].bhp/PSI≈1000
            end
        end
        sim,config=JD.setup_reservoir_simulator(case;TOL...,initial_dt=SEC,max_timestep=SEC)
        JD.CaseValidation.validate(case;info_level=-2)
        for w in WELLS
            @assert case.parameters[w][:WellIndices]==sim.storage.state0[w][:WellIndices]
        end
    end
    elapsed=@elapsed raw=J.simulate!(sim,case.dt;forces=case.forces,config=config,restart=false,start_date=case.start_date)
    @assert length(raw.states)==length(raw.reports)==DAYS
    counts=J.report_stats(raw.reports)
    println("SOLVED ",id," ",grid," ",elapsed," ",counts.ministeps);flush(stdout)
    output=@elapsed begin
        result=JD.ReservoirSimResult(case,raw)
        export_case(dir,result,original,plan)
    end
    extract=grid=="coarse" ? (@elapsed save_connections(dir,case,result,id)) : 0.
    write(joinpath(dir,"timing.csv"),"solve_s,ministeps,newtons,linear_iterations,setup_s,export_s,extract_s,wall_s\n$(elapsed),$(counts.ministeps),$(counts.newtons),$(counts.linear_iterations),$setup,$output,$extract,$((time_ns()-start)/1e9)\n")
end
function main()
    id, grid, py = ARGS
    @assert grid in ("fine","coarse")
    startswith(id,"Y") && grid=="fine" && @assert isfile(joinpath(HERE,"work","release_gate.json"))
    plans=proposals()
    original=deserialize(C2)
    c=case_for_plan(original,plans[id])
    configure!(c)
    static_check(c)
    dir=joinpath(OUT,id,grid)
    @assert !ispath(dir)
    mkpath(dir)
    simulate_case(id,grid,plans[id],dir)
    run(`$py -B -X utf8 $(joinpath(@__DIR__,"qc.py")) $id $grid`)
end
main()
