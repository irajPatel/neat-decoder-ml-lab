# Power of a SYNTHESISED (not placed, not routed) neat_decoder with OpenSTA: an estimate before place and route.
# A copy of the challenge's flow/tools/power_sta.tcl with two changes: no SPEF (there are no routed wires yet), and
# the wire capacitance comes from a wire-load model of the sky130 liberty (WLM: Small, Medium, Large or none).
# Environment: TOP NETLIST LIB_SC PERIOD_NS OUT ACT_TCL WLM.
set OUT $::env(OUT)
foreach l $::env(LIB_SC) { read_liberty $l }
read_verilog $::env(NETLIST)
link_design $::env(TOP)
if {$::env(WLM) ne "none"} {
  set_wire_load_mode top
  set_wire_load_model -name $::env(WLM)
  puts "wire-load model $::env(WLM)"
}
set period $::env(PERIOD_NS)
create_clock -name clk -period $period -waveform [list 0.0 [expr {$period / 2.0}]] [get_ports clk]
set_propagated_clock [all_clocks]
file mkdir $OUT
set_power_activity -input -activity 0.0 -duty 0.0
puts "sourcing activities $::env(ACT_TCL)"
source $::env(ACT_TCL)
report_power -digits 6 > $OUT/power_vcd.rpt
report_power -instances [get_cells *] -digits 4 > $OUT/power_vcd_by_instance.rpt
puts "WROTE $OUT/power_vcd.rpt"
