using JutulDarcy, Serialization, DelimitedFiles, Dates, LinearAlgebra, SHA, TOML
const JD = JutulDarcy
const J = JD.Jutul
BLAS.set_num_threads(1)

function csvrow(io, x...)
    println(io, join(x, ','))
end

function getpartition(path, n)
    data = readdlm(path, ',', Int; skipstart=1)
    @assert size(data)==(n,2) && data[:,1]==collect(1:n)
    p=data[:,2]
    @assert sort!(unique(p))==collect(1:maximum(p))
    groups=[Int[] for _ in 1:maximum(p)]
    for (i,k) in enumerate(p)
        push!(groups[k],i)
    end
    return p,groups
end

function remap_wells(model, p, groups)
    wells=JD.get_model_wells(model; data_domain=true)
    result=J.DataDomain[]
    for (name,old) in pairs(wells)
        w=J.physical_representation(old)
        @assert w isa JD.SimpleWell
        cells=p[w.perforations.reservoir]
        @assert all(i -> length(groups[i])==1,cells) "Every modeled completion must remain a fine singleton"
        perf=merge(w.perforations, (reservoir=cells,))
        repr=JD.SimpleWell(perf,w.surface,w.name,w.explicit_dp,w.multiwell)
        push!(result,J.DataDomain(repr,deepcopy(old.entities),deepcopy(old.data)))
    end
    return result
end

function transfer_model(fine,p,groups)
    m=fine.model
    d=JD.reservoir_domain(m)
    for k in (:pvtnum,:satnum,:eqlnum,:fluxnum)
        if haskey(d,k)
            val=d[k]
            @assert all(g -> all(i->val[i]==val[g[1]],g),groups) "Mixed coarse region: $k"
        end
    end
    c=JD.coarsen_reservoir(d,p)
    model=JD.setup_reservoir_model(c,m[:Reservoir].system; wells=remap_wells(m,p,groups))
    @assert collect(keys(model.models))==collect(keys(m.models))
    cellmap=J.FiniteVolumeGlobalMap(first.(groups),Int[])
    for (k,cm) in pairs(model.models)
        fm=m[k]
        for kind in (:primary,:secondary,:parameters)
            vars=J.get_variables_by_type(fm,kind)
            new=J.get_variables_by_type(cm,kind)
            empty!(new)
            for (v,def) in pairs(vars)
                new[v]=k==:Reservoir ? J.subvariable(def,cellmap) : deepcopy(def)
            end
        end
        empty!(cm.output_variables)
        append!(cm.output_variables, fm.output_variables)
    end
    @assert length(model.cross_terms)==length(m.cross_terms)
    return model
end

function transfer_parameters(model,fine,groups,tpath)
    params=J.setup_parameters(model)
    if !isfile(tpath)
        error("Missing approved flow-equivalent coarse T ledger: $tpath")
    end
    t=Dict{Tuple{Int,Int},Float64}()
    for line in Iterators.drop(eachline(tpath),1)
        a,b,x=split(line,',')
        key=minmax(parse(Int,a),parse(Int,b))
        value=parse(Float64,x)
        @assert isfinite(value) && value>=0 && !haskey(t,key)
        t[key]=value
    end
    nb=J.get_neighborship(JD.reservoir_mesh(model))
    @assert size(nb,2)==length(t) "Native coarse topology differs from the verified ledger"
    used=Set{Tuple{Int,Int}}()
    trans=params[:Reservoir][:Transmissibilities]
    for j in axes(nb,2)
        key=minmax(nb[1,j],nb[2,j])
        @assert !(key in used)
        trans[j]=t[key]
        push!(used,key)
    end
    @assert Set(keys(t))==used
    fp=fine.parameters[:Reservoir]
    cp=params[:Reservoir]
    fvol=fp[:StaticFluidVolume]
    for (k,v) in pairs(fp)
        if k==:Transmissibilities || k==:TwoPointGravityDifference
            continue
        end
        @assert J.associated_entity(J.get_parameters(fine.model[:Reservoir])[k])==J.Cells() "Unhandled reservoir parameter $k"
        if v isa AbstractVector
            for (j,inds) in enumerate(groups)
                if k==:StaticFluidVolume
                    cp[k][j]=sum(fvol[inds])
                else
                    cp[k][j]=length(inds)==1 ? v[first(inds)] : sum(v[inds].*fvol[inds])/sum(fvol[inds])
                end
            end
        elseif v isa AbstractMatrix
            for (j,inds) in enumerate(groups)
                for i in axes(v,1)
                    cp[k][i,j]=length(inds)==1 ? v[i,first(inds)] : sum(v[i,inds].*fvol[inds])/sum(fvol[inds])
                end
            end
        else
            error("Unhandled field shape for $k")
        end
    end
    for k in keys(model.models)
        if k!=:Reservoir
            @assert keys(params[k])==keys(fine.parameters[k])
            params[k]=deepcopy(fine.parameters[k])
        end
    end
    @assert abs(sum(fvol)-sum(cp[:StaticFluidVolume]))/sum(fvol)<1e-12
    return params
end

# Reservoir mass flash at a fixed stock-tank composition. At each trial pressure p,
# use the dissolved/vaporized saturation limits to partition stock-tank oil/gas.
# Then solve V_water(p)+V_oil(p)+V_gas(p)=pressure-dependent rock pore volume(p).
function flash_volume(p,i,mass,ρ,shr,rsvar,rvvar,rock,pvref)
    wat,oil,gas=mass./ρ
    a=JD.region(rsvar.regions,i)
    g=JD.region(rvvar.regions,i)
    rsmax=JD.table_by_region(rsvar.rs_max,a)
    rvmax=JD.table_by_region(rvvar.rv_max,g)
    rs,rv=rsmax(p),rvmax(p)
    if oil*rs>=gas
        rs=oil>0 ? gas/oil : 0.
        rv=0.
        vo,vg=oil,0.
        phase=JD.OilOnly
    elseif gas*rv>=oil
        rv=oil/gas
        rs=0.
        vo,vg=0.,gas
        phase=JD.GasOnly
    else
        determinant=1-rs*rv
        @assert determinant>0
        vo,vg=(oil-rv*gas)/determinant,(gas-rs*oil)/determinant
        phase=JD.OilAndGas
    end
    @assert min(vo,vg,wat)>=0
    bw=JD.shrinkage(shr.pvt[1],shr.regions,p,i)
    bo=JD.shrinkage(shr.pvt[2],shr.regions,p,rs,i)
    bg=JD.shrinkage(shr.pvt[3],shr.regions,p,rv,i)
    reg=JD.region(rock.regions,i)
    p_ref=JD.scalar_for_pressure(JD.table_by_region(rock.reference_pressure,reg),p)
    c=JD.scalar_for_pressure(JD.table_by_region(rock.expansion,reg),p)
    x=c*(p-p_ref)
    v=pvref*(1+x+0.5*x*x)
    return wat/bw,vo/bo,vg/bg,v,phase,rs,rv
end

function projected_state(model,fine,params,groups,out)
    fmod=fine.model[:Reservoir]
    rm=model[:Reservoir]
    fs=fine.state0[:Reservoir]
    fp=fine.parameters[:Reservoir]
    cp=params[:Reservoir]
    fstate=J.evaluate_all_secondary_variables(fmod,fs,fp)
    sv=J.get_secondary_variables(rm)
    rock=sv[:FluidVolume]
    @assert rock isa JD.LinearlyCompressiblePoreVolume
    shrink=sv[:ShrinkageFactors]
    @assert shrink isa JD.DeckShrinkageFactors
    @assert isnothing(shrink.watdent) "Water density correction requires a compatible flash"
    rs,rv=sv[:Rs],sv[:Rv]
    ρ=collect(JD.reference_densities(rm.system))
    @assert Tuple(JD.phase_indices(rm.system))==(1,2,3) "Expected water, oil, gas phase order"
    pvref=cp[:StaticFluidVolume]
    n=length(groups)
    p,sw=similar(pvref),similar(pvref)
    xx=Vector{JD.BlackOilX{Float64}}(undef,n)
    mass=zeros(3,n)
    pvmean=similar(pvref)
    for (j,g) in enumerate(groups)
        m=vec(sum(fstate[:TotalMasses][:,g];dims=2))
        mass[:,j].=m
        fvol=fp[:StaticFluidVolume][g]
        pvmean[j]=sum(fs[:Pressure][g].*fvol)/sum(fvol)
        if length(g)==1
            i=only(g)
            p[j]=fs[:Pressure][i]
            sw[j]=fs[:ImmiscibleSaturation][i]
            xx[j]=fs[:BlackOilUnknown][i]
            continue
        end
        val=(pa)->flash_volume(pa,j,m,ρ,shrink,rs,rv,rock,pvref[j])
        eps_s=JD.MINIMUM_COMPOSITIONAL_SATURATION
        residual(z)=z[1]+z[2]+z[3]-(1+eps_s)*z[4]
        lo,hi=max(1e5,0.5*minimum(fs[:Pressure][g])),2*maximum(fs[:Pressure][g])
        @assert residual(val(lo))>=0 && residual(val(hi))<=0 "Component-volume pressure root not bracketed in cell $j"
        for _ in 1:47
            mid=(lo+hi)/2
            if residual(val(mid))>0
                lo=mid
            else
                hi=mid
            end
        end
        p[j]=(lo+hi)/2
        vwater,voil,vgas,vol,phase,rd,rvap=val(p[j])
        @assert isapprox(vwater+voil+vgas,(1+eps_s)*vol;rtol=1e-10,atol=1e-12)
        sw[j]=vwater/vol
        x=phase==JD.OilAndGas ? vgas/vol : (phase==JD.OilOnly ? rd : rvap)
        xx[j]=JD.BlackOilX(x,phase)
    end
    state=deepcopy(fine.state0)
    state[:Reservoir]=J.setup_state(rm,Dict(:Pressure=>p,:ImmiscibleSaturation=>sw,:BlackOilUnknown=>xx))
    evaluated=J.evaluate_all_secondary_variables(rm,state[:Reservoir],cp)
    cmass=evaluated[:TotalMasses]
    rel=abs.(cmass.-mass)./max.(mass,1.0)
    error=maximum(rel)
    pjump=maximum(abs.(p.-pvmean))/1e5
    println("STATE max relative mass error=$error P jump max bar=$pjump");flush(stdout)
    open(joinpath(out,"assembly_restart_totals.csv"),"w") do io
        csvrow(io,"component,original_kg,projected_kg,relative_global_change,max_block_relative_error")
        for (k,phase) in enumerate(("water","oil","gas"))
            a,b=sum(mass[k,:]),sum(cmass[k,:])
            csvrow(io,phase,a,b,(b-a)/a,maximum(rel[k,:]))
        end
    end
    open(joinpath(out,"assembly_projected_cells.csv"),"w") do io
        csvrow(io,"coarse_cell,member_count,pvmean_pressure_bar,conservative_pressure_bar,sw,so,sg")
        s=evaluated[:Saturations]
        for j in eachindex(p)
            csvrow(io,j,length(groups[j]),pvmean[j]/1e5,p[j]/1e5,s[:,j]...)
        end
    end
    @assert error<1e-6 "Per-block component inventory inconsistent with native JutulDarcy physics: $error"
    return state,error,pjump
end

function assemble(fine,out,path,mode)
    p,groups=getpartition(joinpath(path,"partition.csv"),length(fine.state0[:Reservoir][:Pressure]))
    println("BUILD $(length(p)) fine cells => $(length(groups)) screened coarse cells");flush(stdout)
    t0=time()
    model=transfer_model(fine,p,groups)
    println("MODEL_BUILT $(time()-t0) s");flush(stdout)
    params=transfer_parameters(model,fine,groups,joinpath(path,"transmissibilities.csv"))
    state,error,pjump=projected_state(model,fine,params,groups,out)
    @assert all(f->all(isnothing,values(f[:Reservoir])),fine.forces) "Grid-indexed reservoir forces need explicit remapping"
    # Perforations are retained one-for-one in identical order, so all masks and well controls copy exactly.
    case=J.JutulCase(model,copy(fine.dt),copy(fine.forces);state0=state,parameters=params,start_date=fine.start_date)
    @assert case.dt==fine.dt && case.start_date==fine.start_date
    @assert first(case.forces)[:Facility].control==first(fine.forces)[:Facility].control
    JD.CaseValidation.validate(case;info_level=-2)
    sim,_=JD.setup_reservoir_simulator(case;info_level=-1)
    @assert params[:Reservoir][:Transmissibilities]==sim.storage.state0[:Reservoir][:Transmissibilities]
    wells=JD.get_model_wells(model;data_domain=true)
    nperf=0
    for name in keys(wells)
        @assert sim.storage.state0[name][:WellIndices]==fine.parameters[name][:WellIndices]
        @assert sim.storage.state0[name][:PerforationGravityDifference]==fine.parameters[name][:PerforationGravityDifference]
        nperf+=length(fine.parameters[name][:WellIndices])
    end
    target=joinpath(out,mode=="checkpoint" ? "coarse_checkpoint.jls" : "assembly_preflight_case.jls")
    @assert !isfile(target)
    serialize(target,case)
    data=Dict("kind"=>mode,"start_date"=>string(case.start_date),"fine_cells"=>length(p),
        "coarse_cells"=>length(groups),"native_pressure_SI"=>"Pa","native_transmissibility_SI"=>"m3",
        "native_preserved_perforations"=>nperf,"faces"=>length(params[:Reservoir][:Transmissibilities]),
        "max_relative_component_error"=>error,"max_pressure_vs_pvmean_change_bar"=>pjump,
        "output"=>basename(target),"sha256"=>open(io->bytes2hex(sha256(io)),target),"elapsed_s"=>time()-t0)
    open(joinpath(out,"assembly_"*mode*"_status.toml"),"w") do io
        TOML.print(io,data)
    end
    println("ASSEMBLY_PASS ",target);flush(stdout)
end

mode,path,source,out = ARGS
mkpath(out)
fine=mode=="checkpoint" ? deserialize(source) : JD.setup_case_from_data_file(JD.GeoEnergyIO.parse_data_file(source);verbose=false)
assemble(fine,out,path,mode)
