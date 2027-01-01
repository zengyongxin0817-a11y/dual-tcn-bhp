using JutulDarcy
const JD=JutulDarcy
const J=JD.Jutul
emit(io,args...)=println(io,join(args,','))
function static_exports(case,out)
    domain=JD.reservoir_domain(case.model)
    mesh=J.physical_representation(domain)
    cells=J.number_of_cells(mesh)
    rp=case.parameters[:Reservoir]
    state=case.state0[:Reservoir]
    neighbors=J.get_neighborship(mesh)
    geom=domain[:cell_centroids]
    pv=rp[:StaticFluidVolume]
    perm=domain[:permeability]
    open(joinpath(out,"fine_cells.csv"),"w") do io
        emit(io,"cell,i,j,k,x_m,y_m,z_m,pv_m3,porosity,perm_x_m2,perm_y_m2,perm_z_m2,p_pa,sw,so,sg")
        for n in 1:cells
            emit(io,n,J.cell_ijk(mesh,n)...,geom[:,n]...,pv[n],domain[:porosity][n],
                perm[:,n]...,state[:Pressure][n],state[:Saturations][:,n]...)
        end
    end
    tr=rp[:Transmissibilities]
    @assert length(tr)==size(neighbors,2)
    open(joinpath(out,"fine_faces.csv"),"w") do io
        emit(io,"face,cell_a,cell_b,transmissibility_m3")
        for n in eachindex(tr)
            emit(io,n,neighbors[:,n]...,tr[n])
        end
    end
    open(joinpath(out,"fine_completions.csv"),"w") do io
        emit(io,"well,completion,cell,wi_m3")
        for (name,well) in sort!(collect(JD.get_model_wells(case)); by=first)
            wi=case.parameters[name][:WellIndices]
            for (c,x) in enumerate(well.perforations.reservoir)
                emit(io,name,c,x,wi[c])
            end
        end
    end
end


deck,out=ARGS
mkpath(out)
case=JD.setup_case_from_data_file(JD.GeoEnergyIO.parse_data_file(deck);verbose=false)
static_exports(case,out)
