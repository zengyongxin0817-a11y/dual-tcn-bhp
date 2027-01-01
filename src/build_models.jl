# Build model snapshots without a scientific forward solve.
const SEC = 86400.0
const STB = 0.158987294928
const PSI = 6894.757293168361
const B = SEC / STB
const WELLS = [:INJE1; [Symbol("PRODU", i) for i in 2:26]]
const CANDIDATES = ("fine", "coarse2")
const DECK = joinpath(ROOT, "models", "source", "SPE9_CP.DATA")
const AUDIT = joinpath(ROOT, "audit")

emit(io, xs...) = println(io, join(xs, ','))
positive(values) = all(x -> isfinite(x) && x > 0, values)
res(case) = case.parameters[:Reservoir]
rstate(case) = case.state0[:Reservoir]
reservoir_mesh_of(case) = JD.reservoir_mesh(JD.reservoir_domain(case.model))
inventory(state) = vec(sum(state[:TotalMasses], dims=2))
function evaluate_initial!(case)
    for key in [:Reservoir; WELLS]
        model = case.model.models[key]
        state = case.state0[key]
        computed = J.evaluate_all_secondary_variables(model, state, case.parameters[key])
        for v in keys(J.get_secondary_variables(model))
            state[v] = computed[v]
        end
    end
    return case
end

function make_models()
    fine = setup_case_from_data_file(DECK)
    evaluate_initial!(fine)
    fine_mesh = reservoir_mesh_of(fine)
    ijk = [Tuple(J.cell_ijk(fine_mesh, c)) for c in 1:9000]
    @assert length(unique(ijk)) == 9000 && maximum(first.(ijk)) == 24
    @assert length(fine.dt) == 90 && all(==(10SEC), fine.dt)
    @assert Set(JD.well_symbols(fine.model)) == Set(WELLS)
    @assert JD.component_names(JD.reservoir_model(fine.model).system) |> x -> lowercase.(string.(collect(x))) == ["aqueous", "liquid", "vapor"] "Inspect mass ordering"
    well_domains = JD.get_model_wells(fine.model, data_domain=true)
    args = Dict(w => (explicit_dp=J.physical_representation(well_domains[w]).explicit_dp, WI=copy(fine.parameters[w][:WellIndices]),
                      skin=copy(well_domains[w][:skin]),
                      radius=copy(well_domains[w][:perforation_radius]),
                      drainage_radius=copy(well_domains[w][:drainage_radius]),
                      surface_conditions=J.physical_representation(well_domains[w]).surface,
                      well_cell_centers=copy(well_domains[w][:cell_centroids]),
                      volumes=copy(fine.parameters[w][:FluidVolume])) for w in WELLS)
    models = Dict("fine" => fine)
    default_models = Dict{String, typeof(fine)}()
    partitions = Dict("fine" => collect(1:9000))
    for (tag, dims) in zip(CANDIDATES[2:end], [(12,13,15)])
        p = JD.partition_reservoir(fine, dims, :ijk)
        @assert maximum(p) == prod(dims)
        layers = [only(unique([ijk[c][3] for c in findall(==(g), p)])) for g in 1:maximum(p)]
        @assert length(unique(layers)) == 15
        for w in WELLS
            fc = J.physical_representation(well_domains[w]).perforations.reservoir
            @assert allunique(p[fc])
        end
        println("BUILD ", tag, " cells=", maximum(p))
        flush(stdout)
        unmodified = coarsen_reservoir_case(fine, p)
        candidate = coarsen_reservoir_case(fine, p; setup_arg=(well_arg=args,))
        evaluate_initial!(candidate)
        @assert res(candidate)[:Transmissibilities] == res(unmodified)[:Transmissibilities]
        default_models[tag] = unmodified
        models[tag] = candidate
        partitions[tag] = p
    end
    write_model_audit(models, default_models, partitions, ijk, well_domains)
    return models
end

function write_model_audit(models, defaults, partitions, ijk, fine_wells)
    fine = models["fine"]
    massf = inventory(rstate(fine))
    @assert positive(massf) "Initial secondary masses must be evaluated"
    rm = JD.reservoir_model(fine.model)
    rho = JD.reference_densities(rm.system)
    open(joinpath(AUDIT,"models.csv"), "w") do io
        emit(io, "model,cells,faces,static_pv_m3,pv_rel_error,min_trans_m3,median_trans_m3,max_trans_m3,initial_water_kg,initial_oil_kg,initial_gas_kg,initial_water_sm3,initial_oil_sm3,initial_gas_sm3,max_component_inventory_error,shared_well_cells,max_block_pv_rel_error,max_block_water_inventory_error,max_block_oil_inventory_error,max_block_gas_inventory_error,min_pressure_psia,max_pressure_psia")
        for tag in CANDIDATES
            c = models[tag]
            pv = res(c)[:StaticFluidVolume]
            tf = res(c)[:Transmissibilities]
            mass = inventory(rstate(c))
            p = partitions[tag]
            coarse_mesh = reservoir_mesh_of(c)
            ct_to_layers = zeros(Int, length(pv))
            targetpv = zeros(length(pv))
            targetmass = zeros(3, length(pv))
            for (f, g) in enumerate(p)
                targetpv[g] += res(fine)[:StaticFluidVolume][f]
                targetmass[:,g] .+= rstate(fine)[:TotalMasses][:,f]
                ct_to_layers[g] = ijk[f][3]
            end
            blockpv = maximum(abs.((pv .- targetpv)./targetpv))
            blockmass = vec(maximum(abs.(rstate(c)[:TotalMasses] .- targetmass)./max.(targetmass, max.(1.0, maximum(targetmass,dims=2)*1e-5)),dims=2))
            inventory_error = maximum(abs.((mass .- massf)./max.(abs.(massf), 1.0)))
            println("QC ",tag," pv=",extrema(pv)," t=",extrema(tf)," mf=", massf," mc=",mass," blockpv=",blockpv," blockmass=",blockmass)
            sat = rstate(c)[:Saturations]
            @assert positive(pv) && positive(tf) && isfinite(inventory_error)
            @assert abs(sum(pv)/sum(res(fine)[:StaticFluidVolume]) - 1) < 1e-8 && blockpv < 1e-8
            @assert inventory_error <= 0.01 && positive(rstate(c)[:Pressure])
            @assert minimum(sat) >= -1e-8 && maximum(sat) <= 1+1e-8 && maximum(abs.(sum(sat,dims=1) .- 1)) < 1e-8
            @assert JD.reservoir_model(c.model).system === rm.system
            for key in (:satnum,:eqlnum,:pvtnum)
                coarse_region = JD.reservoir_domain(c.model)[key]
                fine_region = JD.reservoir_domain(fine.model)[key]
                @assert all(coarse_region[p] .== fine_region)
            end
            wc = [p[cell] for w in WELLS for cell in J.physical_representation(fine_wells[w]).perforations.reservoir]
            emit(io, tag, length(pv), length(tf), sum(pv), sum(pv)/sum(res(fine)[:StaticFluidVolume])-1,
                 minimum(tf), median(tf), maximum(tf), mass..., (mass./collect(rho))..., inventory_error, length(wc)-length(unique(wc)),
                 blockpv, blockmass..., extrema(rstate(c)[:Pressure]./PSI)...)
            open(joinpath(AUDIT, "$(tag)_faces.csv"), "w") do faces
                emit(faces, "id,left,right,left_layer,right_layer,trans_m3,gravity_potential_difference_m2_s2")
                N = J.get_neighborship(coarse_mesh)
                for f in eachindex(tf)
                    a,b = N[:,f]
                    emit(faces,f,a,b,ct_to_layers[a],ct_to_layers[b],tf[f],res(c)[:TwoPointGravityDifference][f])
                end
            end
            open(joinpath(AUDIT, "$(tag)_initial_cells.csv"),"w") do cells
                emit(cells,"cell,layer,pv_m3,p_psia,sw,so,sg,rs,water_kg,oil_kg,gas_kg,x_m,y_m,z_m")
                cd = JD.reservoir_domain(c.model)
                rs = rstate(c)
                for i in eachindex(pv)
                    emit(cells,i,ct_to_layers[i],pv[i],rs[:Pressure][i]/PSI,sat[:,i]...,rs[:Rs][i],rs[:TotalMasses][:,i]...,cd[:cell_centroids][:,i]...)
                end
            end
        end
    end
    open(joinpath(AUDIT, "partition.csv"), "w") do io
        emit(io, "fine_cell,i,j,k,coarse2_cell")
        for f in eachindex(ijk)
            emit(io, f, ijk[f]..., partitions["coarse2"][f])
        end
    end
    open(joinpath(AUDIT,"completions.csv"),"w") do io
        emit(io,"model,well,completion,fine_cell,i,j,k,assigned_cell,reference_depth_m,fine_wi_m3,used_wi_m3,unmodified_default_wi_m3,radius_m,drainage_radius_m,skin,fine_gravity_m2_s2,coarse_gravity_m2_s2")
        for tag in CANDIDATES, w in WELLS
            c = models[tag]
            wd = JD.get_model_wells(c.model, data_domain=true)[w]
            wc = J.physical_representation(wd).perforations.reservoir
            fc = J.physical_representation(fine_wells[w]).perforations.reservoir
            @assert wc == partitions[tag][fc]
            wi = c.parameters[w][:WellIndices]
            fi = fine.parameters[w][:WellIndices]
            df = get(defaults, tag, fine).parameters[w][:WellIndices]
            @assert positive(wi) && wi ≈ fi
            @assert wd[:cell_centroids][3,1] == fine_wells[w][:cell_centroids][3,1]
            @assert c.parameters[w][:FluidVolume] ≈ fine.parameters[w][:FluidVolume]
            for k in eachindex(fc)
                emit(io,tag,w,k,fc[k],ijk[fc[k]]...,wc[k],wd[:cell_centroids][3,1],fi[k],wi[k],df[k],
                     wd[:perforation_radius][k],wd[:drainage_radius][k],wd[:skin][k],
                     fine.parameters[w][:PerforationGravityDifference][k],c.parameters[w][:PerforationGravityDifference][k])
            end
        end
    end
    for tag in CANDIDATES
        serialize(joinpath(ROOT,"models","$(tag).jls"), models[tag])
    end
end
