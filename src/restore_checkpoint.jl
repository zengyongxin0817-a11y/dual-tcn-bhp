using JutulDarcy, Dates, LinearAlgebra, Serialization, SHA
const JD=JutulDarcy
const J=JD.Jutul
BLAS.set_num_threads(1)

function restore(src,dst,out)
    raw=deserialize(src)
    @assert raw.start_date==DateTime(2004,7,1) && raw.dt[1]==172800.
    # Report output only includes selected secondary variables. Restore missing
    # storage slots through the same model initializer and retain all raw fields.
    initialized=J.setup_state(raw.model,raw.state0)
    for key in keys(initialized)
        for (name,value) in raw.state0[key]
            initialized[key][name]=deepcopy(value)
        end
        for name in keys(J.get_primary_variables(raw.model[key]))
            @assert isequal(initialized[key][name],raw.state0[key][name]) (key,name)
        end
    end
    ready=J.JutulCase(raw.model,copy(raw.dt),copy(raw.forces);
        state0=initialized,parameters=raw.parameters,start_date=raw.start_date,input_data=raw.input_data)
    sim,_=JD.setup_reservoir_simulator(ready;info_level=-1)
    J.update_secondary_variables!(sim.storage,ready.model,true)
    a=raw.state0[:Reservoir]
    b=sim.storage.state0[:Reservoir]
    pmax=maximum(abs,a[:Pressure]-b[:Pressure])
    smax=maximum(abs,a[:Saturations]-b[:Saturations])
    wells=collect(keys(JD.get_model_wells(ready)))
    total(s)=vec(sum(s[:Reservoir][:TotalMasses],dims=2))+
        sum(vec(sum(s[w][:TotalMasses],dims=2)) for w in wells)
    v0,v1=total(raw.state0),total(sim.storage.state0)
    f=maximum(abs.((v0-v1)./v0))
    @assert pmax==0 && smax<1e-12 && f<1e-10 (pmax,smax,f)
    @assert !isfile(dst)
    serialize(dst,ready)
    open(out,"w") do io
        println(io,"status=PASS")
        println(io,"raw_sha256=",bytes2hex(open(sha256,src)))
        println(io,"restart_ready_sha256=",bytes2hex(open(sha256,dst)))
        println(io,"start_date=",ready.start_date)
        println(io,"periods=",length(ready.dt))
        println(io,"p_diff_pa=",pmax)
        println(io,"s_diff=",smax)
        println(io,"relative_inventory_diff=",f)
        println(io,"max_rss=",Sys.maxrss())
    end
    println("RESTORE_PASS ",dst," mass=",f)
end

restore(ARGS...)
