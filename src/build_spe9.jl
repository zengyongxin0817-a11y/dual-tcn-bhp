include("spe9_base.jl")
@assert VERSION==v"1.11.7" && Base.pkgversion(JD)==v"0.4.0"
@assert Base.pkgversion(J)==v"0.5.5" && Base.pkgversion(JD.GeoEnergyIO)==v"1.2.3"
make_models()
